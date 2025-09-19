import os

# Use raw strings for Windows paths
image_folder = r'C:\Users\DELL\Downloads\Smart-Traffic-Light-System-with-OpenCV-YOLOv8m-main\Smart-Traffic-Light-System-with-OpenCV-YOLOv8m-main\dataa\images\train'
label_folder = r'C:\Users\DELL\Downloads\Smart-Traffic-Light-System-with-OpenCV-YOLOv8m-main\Smart-Traffic-Light-System-with-OpenCV-YOLOv8m-main\dataa\labels\train'

for filename in os.listdir(image_folder):
    new_name = filename.replace(' ', '_').replace('(', '').replace(')', '')
    os.rename(os.path.join(image_folder, filename), os.path.join(image_folder, new_name))

for filename in os.listdir(label_folder):
    new_name = filename.replace(' ', '_').replace('(', '').replace(')', '')
    os.rename(os.path.join(label_folder, filename), os.path.join(label_folder, new_name))
