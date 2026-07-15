import json
import uuid
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.models import User
from django.contrib.auth import authenticate, login as auth_login
from django.contrib.auth.decorators import login_required
from django.core.validators import validate_email
from django.core.exceptions import ValidationError
from django.core.files.storage import FileSystemStorage

# Import your data architecture models and ML pipeline engine
from .models import PatientAssessment
from .predict import predict_image

# ==========================================
# 1. USER AUTHENTICATION: MEDICAL REGISTER
# ==========================================
def register(request):
    if request.method == "POST":
        first_name = request.POST.get("first_name")
        last_name = request.POST.get("last_name")
        email = request.POST.get("email")
        password = request.POST.get("password")
        confirm_password = request.POST.get("confirm_password")

        if password != confirm_password:
            return render(request, "register.html", {"error": "Passwords do not match!"})

        try:
            validate_email(email)
        except ValidationError:
            return render(request, "register.html", {"error": "Enter a valid email address."})

        if User.objects.filter(username=email).exists():
            return render(request, "register.html", {"error": "User already exists with this clinical address."})

        User.objects.create_user(
            username=email,
            email=email,
            password=password,
            first_name=first_name,
            last_name=last_name,
        )
        return redirect("login")

    return render(request, "register.html")


# ==========================================
# 2. USER AUTHENTICATION: CLINIC LOGIN
# ==========================================
def login_view(request):
    error = None
    if request.method == "POST":
        email = request.POST.get("email")
        password = request.POST.get("password")
        user = authenticate(request, username=email, password=password)

        if user:
            auth_login(request, user)
            return redirect("dashboard")
        error = "Invalid email or password credentials."

    return render(request, "login.html", {"error": error})


# ==========================================
# 3. CLINICAL INTERACTIVE DASHBOARD WIZARD
# ==========================================
@login_required(login_url="login")
def dashboard(request):
    if request.method == "POST":
        
        # 1. File verification fallback safety evaluation
        if "scanImage" not in request.FILES:
            return render(request, "dashboard.html", {"error": "Please upload a valid MRI or diagnostic scan image."})

        image = request.FILES["scanImage"]
        allowed_extensions = ["jpg", "jpeg", "png", "dcm", "pdf", "tiff"]
        extension = image.name.split(".")[-1].lower()

        if extension not in allowed_extensions:
            return render(request, "dashboard.html", {"error": f"Extension .{extension} not supported. Use DICOM, JPG, PNG, PDF, or TIFF."})

        # 2. Comprehensive form field payload capture
        full_name = request.POST.get("name")
        age = int(request.POST.get("age", 0))
        medical_history = request.POST.get("history", "")
        
        # Generate a fallback unique patient identifier required by your model schema
        patient_id = request.POST.get("patient_id", f"PT-{uuid.uuid4().hex[:8].upper()}")

        # 3. Dual-mode parsing for tracked symptoms arrays
        raw_symptoms_json = request.POST.get("symptoms")
        if raw_symptoms_json:
            try:
                symptoms_list = json.loads(raw_symptoms_json)
            except json.JSONDecodeError:
                symptoms_list = []
        else:
            symptoms_list = request.POST.getlist("symptoms[]")

        # 4. Extract pain tracking and tolerance calibration metrics
        pain_score = int(request.POST.get("painScore", 0))
        pain_duration = request.POST.get("painDuration", "N/A")
        pain_location = request.POST.get("painLocation", "N/A")
        pain_pattern = request.POST.get("painPattern", "N/A")
        
        # 5. Diagnostic imaging type metadata extraction
        scan_type = request.POST.get("scanType", "Pelvic MRI")
        scan_date = request.POST.get("scanDate") or None
        radiology_notes = request.POST.get("radNotes", "")

        # 6. Run machine learning models using a clean temporary file handler instance
        fs = FileSystemStorage()
        filename = fs.save(f"uploads/{image.name}", image)
        filepath = fs.path(filename)

        try:
            prediction, confidence = predict_image(filepath)
        except Exception as e:
            # Clean up the physical file on disk if the prediction pipeline faults out
            if fs.exists(filename):
                fs.delete(filename)
            return render(request, "dashboard.html", {"error": f"Integrated Core Model Pipeline Error: {str(e)}"})

        # 7. Calibration logic matching design risk specifications
        if confidence >= 80:
            risk_level = "HIGH"
        elif confidence >= 50:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        # 8. Build, initialize, and save transaction record to SQL Database table
        assessment = PatientAssessment.objects.create(
            patient_id=patient_id,
            full_name=full_name,
            age=age,
            medical_history=medical_history,
            selected_symptoms=symptoms_list,
            pain_score=pain_score,
            pain_duration=pain_duration,
            pain_location=pain_location,
            pain_pattern=pain_pattern,
            scan_type=scan_type,
            scan_date=scan_date,
            radiology_notes=radiology_notes,
            mri_image=filename,  # Assign file path reference
            verdict_level=risk_level,
            confidence_score=round(confidence, 2)
        )

        # 9. Clean transactional routing via Primary Key instance assignment
        return redirect("assessment_result", pk=assessment.pk)

    # Hand off directly to dashboard template
    return render(request, "dashboard.html")


# ==========================================
# 4. SECURE DIAGNOSTIC ASSESSMENT REPORT
# ==========================================
@login_required(login_url="login")
def result_view(request, pk):
    """Fetches diagnostic execution data from database securely."""
    assessment = get_object_or_404(PatientAssessment, pk=pk)
    
    context = {
        "assessment": assessment,
        "verdict_class": assessment.verdict_level.lower(),  # Dynamic string mapping directly to CSS classes
    }
    return render(request, "result.html", context)