from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),  # 前端主页
    path('analyze/', views.analyze_reactor, name='analyze_reactor'),  # 拟合/历史查询
    path('delete-history/<uuid:record_id>/', views.delete_history, name='delete_history'),  # 删除单条记录
    path('clear-history/', views.clear_history, name='clear_history'),  # 清空所有记录
    path('download/<str:filename>/', views.download_data, name='download_data'),  # 下载拟合文件
]