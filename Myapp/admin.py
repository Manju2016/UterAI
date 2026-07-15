from django.contrib import admin
from .models import PatientAssessment

# This tells Django to display your patient records inside the admin dashboard
admin.site.register(PatientAssessment)