from django.db import models
from django.core.validators import MinValueValidator, MaxValueValidator

class PatientAssessment(models.Model):
    # --- Step 1: Patient Details ---
    patient_id = models.CharField(max_length=50, verbose_name="Patient ID")
    full_name = models.CharField(max_length=150, verbose_name="Full Name")
    age = models.PositiveIntegerField(validators=[MinValueValidator(0), MaxValueValidator(120)])
    assessment_date = models.DateField(auto_now_add=True)
    medical_history = models.TextField(blank=True, null=True, verbose_name="Clinical History")

    # --- Step 2: Clinical Symptoms & Pain Parameters ---
    # Using JSONField to seamlessly store the checkbox selections as a Python list
    selected_symptoms = models.JSONField(default=list, verbose_name="Symptoms Checked")
    pain_score = models.IntegerField(
        validators=[MinValueValidator(0), MaxValueValidator(10)],
        verbose_name="Pain Score (0-10)"
    )
    pain_duration = models.CharField(max_length=100)
    pain_location = models.CharField(max_length=100)
    pain_pattern = models.CharField(max_length=100)

    # --- Step 3: Scan Information ---
    scan_type = models.CharField(max_length=50, default="Pelvic MRI")
    scan_date = models.DateField(blank=True, null=True)
    radiology_notes = models.TextField(blank=True, null=True)
    mri_image = models.ImageField(upload_to="uploads/", blank=True, null=True)

    # --- Step 4: Machine Learning Inference Outputs ---
    verdict_level = models.CharField(max_length=20, default="LOW")  # LOW, MEDIUM, HIGH
    confidence_score = models.FloatField(default=0.0)

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Assessment {self.id} - {self.full_name} ({self.verdict_level} Risk)"