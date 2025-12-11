from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('analyze/', views.analyze_reactor, name='analyze'),
    path('delete_history/<uuid:record_id>/', views.delete_history, name='delete_history'),
    path('clear_history/', views.clear_history, name='clear_history'),
    path('history/<uuid:record_id>/', views.get_history_record, name='get_history_record'),
    path('download/<str:filename>/', views.download_data, name='download_data'),
]