from fastapi import FastAPI, HTTPException, Query, status, Depends, Request
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from passlib.context import CryptContext
from jose import JWTError, jwt
import uuid

app = FastAPI(
    title="Advanced Notebook API",
    description="A more robust and secure API for managing notes with user authentication, roles, search, pagination, timestamps, tags, soft delete, rate limiting, and CORS.",
    version="3.0.0"
)

origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "*"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SECRET_KEY = "your-super-secret-jwt-key"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

users_db: Dict[uuid.UUID, "UserInDB"] = {}
notes_db: Dict[int, "Note"] = {}
next_note_id = 1

request_counts: Dict[str, Dict[datetime, int]] = {}
RATE_LIMIT_DURATION_SECONDS = 60
RATE_LIMIT_MAX_REQUESTS = 100

class User(BaseModel):
    username: str
    email: Optional[EmailStr] = None
    full_name: Optional[str] = None
    disabled: Optional[bool] = None
    role: str = "user"

class UserInDB(User):
    hashed_password: str
    id: uuid.UUID

class Token(BaseModel):
    access_token: str
    token_type: str

class TokenData(BaseModel):
    username: Optional[str] = None
    user_id: Optional[uuid.UUID] = None
    role: Optional[str] = None

class Note(BaseModel):
    id: Optional[int] = None
    user_id: uuid.UUID
    title: str
    content: str
    tags: List[str] = []
    created_at: datetime = datetime.now()
    updated_at: datetime = datetime.now()
    is_deleted: bool = False

class NoteCreate(BaseModel):
    title: str
    content: str
    tags: List[str] = []

class NoteUpdate(BaseModel):
    title: Optional[str] = None
    content: Optional[str] = None
    tags: Optional[List[str]] = None
    is_deleted: Optional[bool] = None

class UserCreate(BaseModel):
    username: str
    email: Optional[EmailStr] = None
    full_name: Optional[str] = None
    password: str
    role: str = "user"

def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password: str) -> str:
    return pwd_context.hash(password)

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now() + expires_delta
    else:
        expire = datetime.now() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

async def get_current_user(token: str = Depends(oauth2_scheme)) -> User:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        user_id_str: str = payload.get("user_id")
        user_role: str = payload.get("role", "user")

        if username is None or user_id_str is None:
            raise credentials_exception
        
        user_id = uuid.UUID(user_id_str)
        token_data = TokenData(username=username, user_id=user_id, role=user_role)
    except JWTError:
        raise credentials_exception
    
    user = users_db.get(token_data.user_id)
    if user is None:
        raise credentials_exception
    return user

async def get_current_active_user(current_user: User = Depends(get_current_user)):
    if current_user.disabled:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Inactive user")
    return current_user

async def get_current_admin_user(current_user: User = Depends(get_current_active_user)):
    if current_user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Not enough permissions")
    return current_user

@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    client_ip = request.client.host
    
    if client_ip not in request_counts:
        request_counts[client_ip] = {}
    
    current_time = datetime.now()
    clean_up_threshold = current_time - timedelta(seconds=RATE_LIMIT_DURATION_SECONDS)
    request_counts[client_ip] = {
        ts: count for ts, count in request_counts[client_ip].items() if ts > clean_up_threshold
    }

    current_requests = sum(request_counts[client_ip].values())
    
    if current_requests >= RATE_LIMIT_MAX_REQUESTS:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded. Try again in {RATE_LIMIT_DURATION_SECONDS} seconds.",
            headers={"Retry-After": str(RATE_LIMIT_DURATION_SECONDS)}
        )
    
    request_counts[client_ip][current_time] = request_counts[client_ip].get(current_time, 0) + 1

    response = await call_next(request)
    return response

@app.get("/", tags=["Root"])
async def read_root():
    return {"message": "Welcome to the Advanced Notebook API! Use /docs for API documentation."}

@app.post("/token", response_model=Token, tags=["Auth"])
async def login_for_access_token(form_data: OAuth2PasswordRequestForm = Depends()):
    user_found = None
    for user_id, user_obj in users_db.items():
        if user_obj.username == form_data.username:
            user_found = user_obj
            break

    if not user_found or not verify_password(form_data.password, user_found.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    if user_found.disabled:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Inactive user")

    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user_found.username, "user_id": str(user_found.id), "role": user_found.role},
        expires_delta=access_token_expires,
    )
    return {"access_token": access_token, "token_type": "bearer"}

@app.post("/users/register", response_model=User, status_code=status.HTTP_201_CREATED, tags=["Auth", "Users"])
async def register_user(user: UserCreate):
    for user_obj in users_db.values():
        if user_obj.username == user.username:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Username already registered")
        if user.email and user_obj.email == user.email:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered")

    user_id = uuid.uuid4()
    hashed_password = get_password_hash(user.password)
    user_in_db = UserInDB(
        username=user.username,
        email=user.email,
        full_name=user.full_name,
        disabled=False,
        role=user.role,
        hashed_password=hashed_password,
        id=user_id
    )
    users_db[user_id] = user_in_db
    return User(**user_in_db.model_dump(exclude={"hashed_password"}))

@app.get("/users/me/", response_model=User, tags=["Users"])
async def read_users_me(current_user: User = Depends(get_current_active_user)):
    return current_user

@app.post("/notes/", response_model=Note, status_code=status.HTTP_201_CREATED, tags=["Notes"])
async def create_note(
    note: NoteCreate,
    current_user: User = Depends(get_current_active_user)
):
    global next_note_id
    current_time = datetime.now()
    new_note = Note(
        id=next_note_id,
        user_id=current_user.id,
        title=note.title,
        content=note.content,
        tags=[tag.lower() for tag in note.tags],
        created_at=current_time,
        updated_at=current_time,
        is_deleted=False
    )
    notes_db[next_note_id] = new_note
    next_note_id += 1
    return new_note

@app.get("/notes/", response_model=List[Note], tags=["Notes"])
async def get_notes(
    current_user: User = Depends(get_current_active_user),
    search: Optional[str] = Query(None, description="Search notes by title or content."),
    tag: Optional[List[str]] = Query(None, description="Filter notes by one or more tags."),
    skip: int = Query(0, ge=0, description="Number of items to skip (for pagination)."),
    limit: int = Query(10, ge=1, le=100, description="Maximum number of items to return (for pagination)."),
    include_deleted: bool = Query(False, description="Include soft-deleted notes in the results.")
):
    filtered_notes = []
    for note in notes_db.values():
        if note.user_id != current_user.id:
            continue

        if not include_deleted and note.is_deleted:
            continue

        matches_search = True
        if search:
            search_lower = search.lower()
            if search_lower not in note.title.lower() and search_lower not in note.content.lower():
                matches_search = False
        
        matches_tag = True
        if tag:
            requested_tags_lower = {t.lower() for t in tag}
            note_tags_lower = {t.lower() for t in note.tags}
            if not requested_tags_lower.intersection(note_tags_lower):
                matches_tag = False

        if matches_search and matches_tag:
            filtered_notes.append(note)

    return filtered_notes[skip : skip + limit]

@app.get("/notes/{note_id}", response_model=Note, tags=["Notes"])
async def get_note(
    note_id: int,
    current_user: User = Depends(get_current_active_user)
):
    note = notes_db.get(note_id)
    if not note or note.user_id != current_user.id or note.is_deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found or you don't have access")
    return note

@app.put("/notes/{note_id}", response_model=Note, tags=["Notes"])
async def update_note(
    note_id: int,
    note_update: NoteUpdate,
    current_user: User = Depends(get_current_active_user)
):
    existing_note = notes_db.get(note_id)
    if not existing_note or existing_note.user_id != current_user.id or existing_note.is_deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found or you don't have access")

    update_data = note_update.model_dump(exclude_unset=True)
    
    for key, value in update_data.items():
        if key == "tags" and value is not None:
            setattr(existing_note, key, [tag.lower() for tag in value])
        else:
            setattr(existing_note, key, value)
    
    existing_note.updated_at = datetime.now()
    notes_db[note_id] = existing_note
    return existing_note

@app.delete("/notes/{note_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Notes"])
async def delete_note(
    note_id: int,
    hard_delete: bool = Query(False, description="Permanently delete the note instead of soft deleting."),
    current_user: User = Depends(get_current_active_user)
):
    note = notes_db.get(note_id)
    if not note or note.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found or you don't have access")

    if hard_delete:
        del notes_db[note_id]
        return
    else:
        if note.is_deleted:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Note is already soft-deleted.")
        
        note.is_deleted = True
        note.updated_at = datetime.now()
        notes_db[note_id] = note
        return

@app.post("/notes/{note_id}/restore", response_model=Note, tags=["Notes"])
async def restore_note(
    note_id: int,
    current_user: User = Depends(get_current_active_user)
):
    note = notes_db.get(note_id)
    if not note or note.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found or you don't have access")
    
    if not note.is_deleted:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Note is not soft-deleted and cannot be restored.")
    
    note.is_deleted = False
    note.updated_at = datetime.now()
    notes_db[note_id] = note
    return note

@app.get("/admin/notes/", response_model=List[Note], tags=["Admin"])
async def get_all_notes_admin(
    current_admin_user: User = Depends(get_current_admin_user),
    search: Optional[str] = Query(None, description="Search all notes by title or content."),
    tag: Optional[List[str]] = Query(None, description="Filter all notes by one or more tags."),
    skip: int = Query(0, ge=0, description="Number of items to skip (for pagination)."),
    limit: int = Query(10, ge=1, le=100, description="Maximum number of items to return (for pagination)."),
    include_deleted: bool = Query(True, description="Include soft-deleted notes in the results (default True for admin).")
):
    filtered_notes = []
    for note in notes_db.values():
        if not include_deleted and note.is_deleted:
            continue

        matches_search = True
        if search:
            search_lower = search.lower()
            if search_lower not in note.title.lower() and search_lower not in note.content.lower():
                matches_search = False
        
        matches_tag = True
        if tag:
            requested_tags_lower = {t.lower() for t in tag}
            note_tags_lower = {t.lower() for t in note.tags}
            if not requested_tags_lower.intersection(note_tags_lower):
                matches_tag = False

        if matches_search and matches_tag:
            filtered_notes.append(note)

    return filtered_notes[skip : skip + limit]

@app.get("/admin/notes/{note_id}", response_model=Note, tags=["Admin"])
async def get_note_admin(
    note_id: int,
    current_admin_user: User = Depends(get_current_admin_user)
):
    note = notes_db.get(note_id)
    if not note:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found")
    return note

@app.put("/admin/notes/{note_id}", response_model=Note, tags=["Admin"])
async def update_note_admin(
    note_id: int,
    note_update: NoteUpdate,
    current_admin_user: User = Depends(get_current_admin_user)
):
    existing_note = notes_db.get(note_id)
    if not existing_note:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found")

    update_data = note_update.model_dump(exclude_unset=True)
    
    for key, value in update_data.items():
        if key == "tags" and value is not None:
            setattr(existing_note, key, [tag.lower() for tag in value])
        else:
            setattr(existing_note, key, value)
    
    existing_note.updated_at = datetime.now()
    notes_db[note_id] = existing_note
    return existing_note