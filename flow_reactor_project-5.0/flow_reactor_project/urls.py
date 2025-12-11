from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', include('flow_reactor_app.urls')),
    path('download/<str:filename>/', include('flow_reactor_app.urls')),  # 下载路由
] + static(settings.STATIC_URL, document_root=settings.STATIC_ROOT)