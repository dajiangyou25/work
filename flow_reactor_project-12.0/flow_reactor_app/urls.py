
from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),  # 主页
    path('analyze/', views.analyze_reactor, name='analyze_reactor'),  # 核心分析接口
    path('inverse-kinetics/', views.inverse_kinetics, name='inverse_kinetics'),  # 反推动力学参数
]
