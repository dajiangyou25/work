# flow_reactor_project/asgi.py
import os
from django.core.asgi import get_asgi_application
from channels.routing import ProtocolTypeRouter, URLRouter
from flow_reactor_app.routing import websocket_urlpatterns

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'flow_reactor_project.settings')

application = ProtocolTypeRouter({
  "http": get_asgi_application(),
  # "websocket": URLRouter(websocket_urlpatterns)
})