from src.dashboard_dash import app as dash_app

# Vercel looks for a WSGI application named `app`
app = dash_app.server
