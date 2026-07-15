from django.urls import path
from .views import register, login_view, dashboard, result_view

urlpatterns = [
    path('register/', register, name='register'),
    path('login/', login_view, name='login'),
    path('', dashboard, name='dashboard'),
    path('result/<int:pk>/', result_view, name='assessment_result'),
]