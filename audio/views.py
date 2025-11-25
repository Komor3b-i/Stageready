from django.shortcuts import render
from django.http import JsonResponse, HttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST

import os
import tempfile
from pathlib import Path

import numpy as np
import librosa


# Create your views here.


def upload_form(_request):
    return HttpResponse(
        """
<!doctype html>
<html>
  <head>
    <meta charset=\"utf-8\" />
    <title>Audio Analyze Test</title>
  </head>
  <body>
    <h1>Upload audio to analyze</h1>
    <form action=\"/audio/analyze/\" method=\"post\" enctype=\"multipart/form-data\"> 
      <input type=\"file\" name=\"file\" accept=\"audio/*\" required />
      <button type=\"submit\">Analyze</button>
    </form>
    <p>Response will display as JSON in the browser.</p>
  </body>
</html>
        """,
        content_type="text/html"
    )


@csrf_exempt
@require_POST
def analyze(request):
    file = request.FILES.get('file')
    if not file:
        return JsonResponse({'error': 'No file uploaded. Use form field name "file".'}, status=400)

    tmp_path = None
    try:
        # On Windows, keep delete=False and close the handle before reading
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.name).suffix) as tmp:
            for chunk in file.chunks():
                tmp.write(chunk)
            tmp.flush()
            tmp_path = tmp.name

        # Load audio after the temp file is closed
        y, sr = librosa.load(tmp_path, sr=22050)

        duration_s = float(librosa.get_duration(y=y, sr=sr))

        # Loudness (RMS)
        rms = librosa.feature.rms(y=y)[0]
        loud_mean = float(np.mean(rms))
        loud_std = float(np.std(rms))

        # Pauses (simple threshold on RMS)
        thr = float(np.mean(rms) * 0.4)
        voiced_mask = rms > thr
        pause_ratio = float(1.0 - (np.sum(voiced_mask) / len(voiced_mask))) if len(voiced_mask) else 0.0

        # Pitch (F0 using pyin)
        f0, voiced_flag, _ = librosa.pyin(y, fmin=50, fmax=400, sr=sr)
        f0 = f0[~np.isnan(f0)] if f0 is not None else np.array([])
        pitch_mean = float(np.mean(f0)) if f0.size else 0.0
        pitch_std = float(np.std(f0)) if f0.size else 0.0

        # Tempo / pace proxy: onset count per second
        onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time")
        syllables_per_sec = float(len(onsets) / duration_s) if duration_s > 0 else 0.0

        # Spectral clarity
        centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0]))
        rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)[0]))

        metrics = {
            'duration_s': duration_s,
            'loud_mean': loud_mean,
            'loud_std': loud_std,
            'pause_ratio': pause_ratio,
            'pitch_mean': pitch_mean,
            'pitch_std': pitch_std,
            'syllables_per_sec': syllables_per_sec,
            'spectral_centroid': centroid,
            'spectral_rolloff': rolloff,
        }

        return JsonResponse(metrics)

    except Exception as exc:
        return JsonResponse({'error': str(exc)}, status=500)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
