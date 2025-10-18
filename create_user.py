# create_user.py
import os
from app import app, db, ModelsBase # Import app, db, and ModelsBase from your Flask app
from models import User # Import the User model
from sqlalchemy import select # Import select for querying
from dotenv import load_dotenv

load_dotenv()

# --- Configuration ---
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "Anifowoseat")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "changeme2") # CHANGE THIS!
ADMIN_FULL_NAME = os.getenv("ADMIN_FULL_NAME", "Admin User")
ADMIN_DEPARTMENT = os.getenv("ADMIN_DEPARTMENT", "IT")
ADMIN_ROLE = os.getenv("ADMIN_ROLE", "admin") # Define the role for the initial user
# --- End Configuration ---

def add_initial_user():
    with app.app_context():
        # Check if user already exists
        stmt = select(User).where(User.username == ADMIN_USERNAME)
        existing_user = db.session.execute(stmt).scalar_one_or_none()
        if existing_user:
            print(f"User '{ADMIN_USERNAME}' already exists.")
            # Optionally update password or details here if needed
            # existing_user.set_password(ADMIN_PASSWORD)
            # db.session.commit()
            # print(f"Password for user '{ADMIN_USERNAME}' updated.")
            return

        # Create new user
        new_user = User(
            username=ADMIN_USERNAME,
            full_name=ADMIN_FULL_NAME,
            department=ADMIN_DEPARTMENT,
            role=ADMIN_ROLE # Set the role
        )
        new_user.set_password(ADMIN_PASSWORD) # Hash the password

        try:
            db.session.add(new_user)
            db.session.commit()
            print(f"User '{ADMIN_USERNAME}' created successfully.")
        except Exception as e:
            db.session.rollback()
            print(f"Error creating user '{ADMIN_USERNAME}': {e}")

if __name__ == "__main__":
    print("Attempting to create initial admin user...")
    # Ensure tables exist first (app.py does this on run, but good practice here too)
    with app.app_context():
         try:
             ModelsBase.metadata.create_all(bind=db.engine)
             print("Database tables checked/created.")
         except Exception as e:
             print(f"Error ensuring tables exist: {e}")
    # Add the user
    add_initial_user()
    print("Script finished.")
