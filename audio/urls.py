from django.urls import path
from .views import analyze, upload_form

urlpatterns = [
    path('upload/', upload_form, name='audio-upload'),
    path('analyze/', analyze, name='analyze'),
]


