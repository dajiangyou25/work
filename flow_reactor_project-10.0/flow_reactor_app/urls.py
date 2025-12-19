# 项目根 urls.py 或 flow_reactor_app/urls.py
from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),  # 主页
    path('analyze/', views.analyze_reactor, name='analyze_reactor'),  # 核心分析接口
    path('progress/<str:job_id>/', views.progress_status, name='progress_status'),  # 进度查询
    path('delete-history/<uuid:record_id>/', views.delete_history, name='delete_history'),  # 删除单条记录
    path('clear-history/', views.clear_history, name='clear_history'),  # 清空所有记录
    path('download/<str:filename>/', views.download_data, name='download_data'),  # 下载文件
]
