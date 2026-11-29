import cv2
import numpy as np

# Kaydırıcılar hareket ettikçe çalışacak boş fonksiyon
def bos(x): pass

img = cv2.imread('/workspace/image_processing/python_bridge/tools/kalibrasyon.png')
h, w = img.shape[:2]

# Arayüz penceresini oluştur
cv2.namedWindow('Ayarlar', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Ayarlar', 400, 250)

# Kaydırıcıları (Trackbar) ekle (Başlangıç değerleri bizim son denediğimiz oranlar)
cv2.createTrackbar('Ust_Y (%)', 'Ayarlar', 12, 100, bos)
cv2.createTrackbar('Alt_Y (%)', 'Ayarlar', 25, 100, bos)
cv2.createTrackbar('Ust_X_Kenar (%)', 'Ayarlar', 35, 50, bos)
cv2.createTrackbar('Alt_X_Kenar (%)', 'Ayarlar', 5, 50, bos)

print("Pencereler açıldı. Ayarları yapın ve çıkmak için 'q' veya 'ESC' tuşuna basın.")

while True:
    # Kaydırıcılardaki anlık değerleri oku ve oranlara (0.0 - 1.0) çevir
    uy = cv2.getTrackbarPos('Ust_Y (%)', 'Ayarlar') / 100.0
    ay = cv2.getTrackbarPos('Alt_Y (%)', 'Ayarlar') / 100.0
    ux = cv2.getTrackbarPos('Ust_X_Kenar (%)', 'Ayarlar') / 100.0
    ax = cv2.getTrackbarPos('Alt_X_Kenar (%)', 'Ayarlar') / 100.0

    # Simetrik yamuk noktalarını oluştur
    src = np.float32([
        [ax * w, ay * h],           # Sol Alt
        [(1.0 - ax) * w, ay * h],   # Sağ Alt
        [(1.0 - ux) * w, uy * h],   # Sağ Üst
        [ux * w, uy * h]            # Sol Üst
    ])
    
    # Kuşbakışı hedefini oluştur ve dönüştür
    dst = np.float32([[160, 360], [480, 360], [480, 0], [160, 0]])
    try:
        M = cv2.getPerspectiveTransform(src, dst)
        bev = cv2.warpPerspective(img, M, (640, 360), flags=cv2.INTER_LINEAR)
    except:
        bev = np.zeros((360, 640, 3), dtype=np.uint8)

    # Yamuğu orijinal görüntünün kopyası üzerine çiz
    onizleme = img.copy()
    cv2.polylines(onizleme, [src.astype(np.int32)], True, (0, 255, 0), 2)

    # Pencereleri göster
    cv2.imshow('Orijinal Kamera (Yesil Yamuk)', onizleme)
    cv2.imshow('Kusbakisi Sonu', bev)

    # Çıkış kontrolü
    key = cv2.waitKey(30) & 0xFF
    if key == 27 or key == ord('q'):
        print("\n--- EN İYİ DEĞERLER BULUNDU ---")
        print("cv_pipeline.py içindeki _ipm_matrix fonksiyonunu şu şekilde güncelle:")
        print(f"src = np.float32([")
        print(f"    [{ax:.2f} * w, {ay:.2f} * h], [{1.0-ax:.2f} * w, {ay:.2f} * h],")
        print(f"    [{1.0-ux:.2f} * w, {uy:.2f} * h], [{ux:.2f} * w, {uy:.2f} * h],")
        print(f"])")
        break

cv2.destroyAllWindows()
