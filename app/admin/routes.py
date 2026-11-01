from functools import wraps
from flask import Blueprint, render_template, abort
from flask_login import login_required, current_user
from sqlalchemy import func

from app.extensions import db
from app.models import User, Analysis

admin_bp = Blueprint("admin", __name__, template_folder="../templates/admin")


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not current_user.is_authenticated or not current_user.is_admin:
            abort(403)
        return view(*args, **kwargs)

    return wrapped


@admin_bp.route("/dashboard")
@login_required
@admin_required
def dashboard():
    total_users = User.query.filter_by(role="user").count()
    total_analyses = Analysis.query.count()

    # Aggregate-only breakdowns — admin cannot view individual user history (KF-13 privacy rule)
    severity_breakdown = (
        db.session.query(Analysis.severity_label, func.count(Analysis.id))
        .group_by(Analysis.severity_label)
        .all()
    )
    skin_type_breakdown = (
        db.session.query(Analysis.skin_type_label, func.count(Analysis.id))
        .group_by(Analysis.skin_type_label)
        .all()
    )

    return render_template(
        "admin/dashboard.html",
        total_users=total_users,
        total_analyses=total_analyses,
        severity_breakdown=severity_breakdown,
        skin_type_breakdown=skin_type_breakdown,
    )
