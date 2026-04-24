package com.example.mlproyect;

import androidx.appcompat.app.AppCompatActivity;
import androidx.core.content.FileProvider;

import android.content.Intent;
import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.TextView;
import android.util.Log;

import com.google.mlkit.vision.common.InputImage;


import com.google.mlkit.vision.face.Face;
import com.google.mlkit.vision.face.FaceDetection;
import com.google.mlkit.vision.face.FaceDetector;
import com.google.mlkit.vision.face.FaceDetectorOptions;


import com.google.mlkit.vision.text.Text;
import com.google.mlkit.vision.text.TextRecognition;
import com.google.mlkit.vision.text.latin.TextRecognizerOptions;


import com.google.mlkit.vision.pose.Pose;
import com.google.mlkit.vision.pose.PoseDetection;
import com.google.mlkit.vision.pose.PoseDetector;
import com.google.mlkit.vision.pose.PoseLandmark;
import com.google.mlkit.vision.pose.accurate.AccuratePoseDetectorOptions;

import java.io.File;
import java.util.*;

public class MainActivity extends AppCompatActivity {

    private static final int REQ_GALLERY = 100;
    private static final int REQ_CAMERA = 101;

    private ImageView imgPreview;
    private TextView txtResult;
    private Bitmap currentBitmap = null;

    private Uri photoUri;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        imgPreview = findViewById(R.id.imgPreview);
        txtResult = findViewById(R.id.txtResult);

        Button btnGallery = findViewById(R.id.btnGallery);
        Button btnCamera = findViewById(R.id.btnCamera);
        Button btnProcess = findViewById(R.id.btnProcess);

        btnGallery.setOnClickListener(v -> openGallery());
        btnCamera.setOnClickListener(v -> openCamera());
        btnProcess.setOnClickListener(v -> {
            if (currentBitmap != null) {
                processImage(currentBitmap);
            } else {
                txtResult.setText("Primero selecciona o toma una imagen.");
            }
        });
    }

    private void openGallery() {
        Intent intent = new Intent(Intent.ACTION_PICK,
                android.provider.MediaStore.Images.Media.EXTERNAL_CONTENT_URI);
        startActivityForResult(intent, REQ_GALLERY);
    }

    private void openCamera() {
        Intent intent = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);

        File photoFile = new File(getExternalCacheDir(), "photo.jpg");
        photoUri = FileProvider.getUriForFile(
                this,
                "com.example.mlproyect.fileprovider",
                photoFile
        );

        intent.putExtra(MediaStore.EXTRA_OUTPUT, photoUri);
        startActivityForResult(intent, REQ_CAMERA);
    }

    private void processImage(Bitmap bitmap) {
        txtResult.setText("Procesando...");
        InputImage image = InputImage.fromBitmap(bitmap, 0);

        analyzeFace(image, faceResult -> {
            analyzeText(image, textResult -> {
                analyzePose(image, poseResult -> {
                    String finalText = "ROSTRO \n" + faceResult +
                            "\n\nTEXTO\n" + textResult +
                            "\n\nPOSE\n" + poseResult;
                    txtResult.setText(finalText);
                });
            });
        });
    }

    private void analyzeFace(InputImage image, ResultCallback callback) {

        FaceDetectorOptions options =
                new FaceDetectorOptions.Builder()
                        .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                        .build();

        FaceDetector detector = FaceDetection.getClient(options);

        detector.process(image)
                .addOnSuccessListener(faces -> {
                    if (faces.isEmpty()) {
                        callback.onResult("No se detectó ninguna persona.");
                        return;
                    }

                    Face face = faces.get(0);
                    StringBuilder sb = new StringBuilder();
                    sb.append("Se detectó al menos una persona.\n");

                    Float smileProb = face.getSmilingProbability();

                    if (smileProb != null) {

                        if (smileProb < 0.3f) {
                            sb.append("La persona parece seria .\n");
                        } else {
                            sb.append("La persona NO parece seria .\n");
                        }

                    } else {
                        sb.append("puede estar sonriendo.\n");
                    }


                    callback.onResult(sb.toString());
                })
                .addOnFailureListener(e -> callback.onResult("Error en rostro: " + e.getMessage()));
    }

    private void analyzeText(InputImage image, ResultCallback callback) {

        TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
                .process(image)
                .addOnSuccessListener(visionText -> {

                    String fullText = visionText.getText();
                    if (fullText.trim().isEmpty()) {
                        callback.onResult("No se detectó texto.");
                        return;
                    }

                    String normalized = fullText
                            .toLowerCase()
                            .replace("\n", " ")
                            .replace("\r", " ")
                            .replaceAll("[^a-záéíóúñ0-9 ]", " ");

                    String[] parts = normalized.split("\\s+");

                    List<String> words = new ArrayList<>();
                    for (String w : parts) {
                        if (!w.trim().isEmpty()) {
                            words.add(w.trim());
                        }
                    }

                    if (words.isEmpty()) {
                        callback.onResult("No se detectaron palabras válidas.");
                        return;
                    }

                    int totalWords = words.size();

                    Map<String, Integer> freq = new HashMap<>();
                    for (String w : words) {
                        freq.put(w, freq.getOrDefault(w, 0) + 1);
                    }

                    String mostWord = null;
                    int mostCount = 0;
                    for (Map.Entry<String, Integer> entry : freq.entrySet()) {
                        if (entry.getValue() > mostCount) {
                            mostWord = entry.getKey();
                            mostCount = entry.getValue();
                        }
                    }

                    String longest = "";
                    for (String w : words) {
                        if (w.length() > longest.length()) {
                            longest = w;
                        }
                    }

                    StringBuilder sb = new StringBuilder();
                    sb.append("Texto detectado:\n").append(fullText).append("\n\n");
                    sb.append("Cantidad total de palabras: ").append(totalWords).append("\n");
                    sb.append("Palabra más repetida: ").append(mostWord)
                            .append(" (").append(mostCount).append(" veces)\n");
                    sb.append("Palabra más larga: ").append(longest)
                            .append(" (").append(longest.length()).append(" letras)");

                    callback.onResult(sb.toString());
                })
                .addOnFailureListener(e -> callback.onResult("Error en OCR: " + e.getMessage()));
    }


    private void analyzePose(InputImage image, ResultCallback callback) {

        AccuratePoseDetectorOptions options =
                new AccuratePoseDetectorOptions.Builder()
                        .setDetectorMode(AccuratePoseDetectorOptions.SINGLE_IMAGE_MODE)
                        .build();

        PoseDetector detector = PoseDetection.getClient(options);

        detector.process(image)
                .addOnSuccessListener(pose -> {

                    StringBuilder sb = new StringBuilder();

                    PoseLandmark nose = pose.getPoseLandmark(PoseLandmark.NOSE);
                    PoseLandmark leftWrist = pose.getPoseLandmark(PoseLandmark.LEFT_WRIST);
                    PoseLandmark rightWrist = pose.getPoseLandmark(PoseLandmark.RIGHT_WRIST);

                    PoseLandmark leftHip = pose.getPoseLandmark(PoseLandmark.LEFT_HIP);
                    PoseLandmark rightHip = pose.getPoseLandmark(PoseLandmark.RIGHT_HIP);
                    PoseLandmark leftKnee = pose.getPoseLandmark(PoseLandmark.LEFT_KNEE);
                    PoseLandmark rightKnee = pose.getPoseLandmark(PoseLandmark.RIGHT_KNEE);

                    boolean handsUp = false;
                    if (nose != null && leftWrist != null && rightWrist != null) {
                        float headY = nose.getPosition().y;
                        handsUp = leftWrist.getPosition().y < headY &&
                                rightWrist.getPosition().y < headY;
                    }

                    if (handsUp) sb.append("Manos arriba de la cabeza.\n");
                    else sb.append("No tiene las manos arriba.\n");

                    boolean sitting = false;
                    if (leftHip != null && rightHip != null && leftKnee != null && rightKnee != null) {
                        float hipY = (leftHip.getPosition().y + rightHip.getPosition().y) / 2f;
                        float kneeY = (leftKnee.getPosition().y + rightKnee.getPosition().y) / 2f;

                        if (kneeY - hipY < 150f) sitting = true;
                    }

                    if (sitting) sb.append("La persona parece estar sentada.");
                    else sb.append("La persona NO parece estar sentada.");

                    callback.onResult(sb.toString());
                })
                .addOnFailureListener(e -> callback.onResult("Error en pose: " + e.getMessage()));
    }
    interface ResultCallback {
        void onResult(String result);
    }


    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);

        if (resultCode == RESULT_OK) {

            //galeria
            if (requestCode == REQ_GALLERY && data != null) {
                Uri selectedImage = data.getData();
                try {
                    currentBitmap = MediaStore.Images.Media.getBitmap(
                            this.getContentResolver(), selectedImage);
                    imgPreview.setImageBitmap(currentBitmap);
                } catch (Exception e) {
                    txtResult.setText("Error al cargar imagen: " + e.getMessage());
                }
            }

            // camara
            else if (requestCode == REQ_CAMERA) {
                try {
                    currentBitmap = MediaStore.Images.Media.getBitmap(
                            this.getContentResolver(), photoUri
                    );
                    imgPreview.setImageBitmap(currentBitmap);
                } catch (Exception e) {
                    txtResult.setText("Error al cargar la foto: " + e.getMessage());
                }
            }
        }
    }
}
