from django.contrib import admin
from django.urls import path, include

urlpatterns = [
    path('admin/', admin.site.urls),  # 管理员后台
    path('', include('flow_reactor_app.urls')),  # 挂载应用路由
]