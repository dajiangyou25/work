# routing.py

from django.urls import re_path
from flow_reactor_project.flow_reactor_app import consumers

websocket_urlpatterns = [
    re_path(r'ws/calculation/$', consumers.CalculationConsumer.as_asgi()),
]