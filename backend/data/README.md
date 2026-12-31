# AASHRAY Database Storage

The legacy JSON file-based database (`climates.json`, `materials.json`) has been completely replaced with **MySQL** as the sole database system.

- Database Name: `aashray_db`
- Tables: `climates`, `materials`, `shelters`, `simulations`, `design_reports`, `users`
- ORM: SQLAlchemy with PyMySQL driver
- Configuration: Controlled via `.env`
- Legacy JSON datasets were replaced by MySQL; seed data is generated directly by `backend/seed_data.py` (from `material_service.py` and `weather_service.py`).
