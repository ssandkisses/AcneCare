"""
One-off helper to create the first admin account.
Usage: python create_admin.py "Admin Name" admin@example.com yourpassword
"""
import sys
from app import create_app
from app.extensions import db, bcrypt
from app.models import User

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python create_admin.py \"Full Name\" email@example.com password")
        sys.exit(1)

    full_name, email, password = sys.argv[1], sys.argv[2].lower(), sys.argv[3]

    app = create_app()
    with app.app_context():
        if User.query.filter_by(email=email).first():
            print(f"User {email} already exists.")
            sys.exit(1)

        user = User(
            full_name=full_name,
            email=email,
            password_hash=bcrypt.generate_password_hash(password).decode("utf-8"),
            role="admin",
        )
        db.session.add(user)
        db.session.commit()
        print(f"Admin account created: {email}")
