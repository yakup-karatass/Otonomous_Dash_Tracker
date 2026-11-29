import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
from rclpy.qos import qos_profile_sensor_data
import sys

class ImageSaver(Node):
    def __init__(self):
        super().__init__("image_saver_node")
        self.bridge = CvBridge()
        # Gazebo sensör verileri best-effort olabildiği için özel QoS profili kullanıyoruz
        self.sub = self.create_subscription(
            Image, 
            "/camera/image", 
            self.image_callback, 
            qos_profile_sensor_data
        )
        self.get_logger().info("Kameradan görüntü bekleniyor...")

    def image_callback(self, msg):
        try:
            # Gelen ROS 2 mesajını OpenCV (BGR) formatına çevir
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            # Dosyayı çalışma dizinine kaydet
            cv2.imwrite("/workspace/kalibrasyon.png", cv_img)
            self.get_logger().info("Görüntü başarıyla yakalandı ve 'kalibrasyon.png' olarak kaydedildi!")
            # Tek bir kare aldıktan sonra düğümü sonlandır
            sys.exit(0)
        except Exception as e:
            self.get_logger().error(f"Görüntü kaydedilemedi: {e}")

def main():
    rclpy.init()
    node = ImageSaver()
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()