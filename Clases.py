import numpy as np
import pydicom
import cv2
import nibabel as nib
import os
from datetime import datetime
from datetime import timedelta
import time
import pandas as pd

class GestorDICOM:
    def __init__(self, ruta_carpeta):
        self.ruta_carpeta = ruta_carpeta
        self.datos_dicom = []
        self.matriz_3d = None
        self.metadatos_estudio = {}
    def cargar_archivos(self):
        print(f"Carga de archivos: {self.ruta_carpeta}")
        valid_extensions = ['.dcm', '.DCM', ''] 
        try:
            archivos_dicom = []
            
            for f in os.listdir(self.ruta_carpeta):
                ruta_completa = os.path.join(self.ruta_carpeta, f)
                if os.path.isfile(ruta_completa):
                    nombre, ext = os.path.splitext(f)
                    if ext in valid_extensions:
                        archivos_dicom.append(ruta_completa)
            self.datos_dicom = [pydicom.dcmread(f) for f in archivos_dicom]
            num_cargados = len(self.datos_dicom)
            if num_cargados == 0:
                print("No se encontraron archivos DICOM válidos en la carpeta.")
            return num_cargados
        except Exception as e:
            print(f"Error al cargar archivos DICOM: {e}")
            return 0
    def extraer_metadatos_estudio(self):
        if not self.datos_dicom:
            return
        ds = self.datos_dicom[0] # Usar el primer dataset para los metadatos de estudio
        self.metadatos_estudio = {
            'Study Date': getattr(ds, 'StudyDate', 'N/A'),
            'Study Time': getattr(ds, 'StudyTime', 'N/A'),
            'Study Modalilty': getattr(ds, 'Modality', 'N/A'),
            'Study Description': getattr(ds, 'StudyDescription', 'N/A'),
            'Series Time': getattr(ds, 'SeriesTime', 'N/A'),
            'Pixel Spacing': getattr(ds, 'PixelSpacing', [1.0, 1.0]),
            'Slice Thickness': getattr(ds, 'SliceThickness', 1.0)
        }
    def reconstruir_3d(self):
        if not self.datos_dicom:
            return
        self.datos_dicom.sort(key=lambda x: getattr(x, 'InstanceNumber', 0))
        slices = []
        for ds in self.datos_dicom:
            img = ds.pixel_array
            if hasattr(ds, 'RescaleSlope') and hasattr(ds, 'RescaleIntercept'):
                 img = img * ds.RescaleSlope + ds.RescaleIntercept
            slices.append(img)
        self.matriz_3d = np.stack(slices, axis=0)
        print(f"Reconstrucción 3D. Forma: {self.matriz_3d.shape}")
    def exportar_a_nifti(self, nombre_archivo: str):
        if self.matriz_3d is None:
            print("La matriz 3D no ha sido reconstruida.")
            return
        try:
            nifti_img = nib.Nifti1Image(self.matriz_3d, np.eye(4))
            nombre_completo = f"{nombre_archivo}.nii.gz"
            nib.save(nifti_img, nombre_completo)
            print(f"Conversión a NIFTI. Archivo guardado como '{nombre_completo}'.")
        except Exception as e:
            print(f"Error al exportar a NIFTI (nibabel): {e}")
    def exportar_info_a_csv(self, nombre_csv: str):
        if not self.datos_dicom:
            print("No hay archivos DICOM cargados para exportar.")
            return
        filas = []
        for ds in self.datos_dicom:
            fila = {
                "Archivo": getattr(ds, "SOPInstanceUID", "N/A"),
                "InstanceNumber": getattr(ds, "InstanceNumber", "N/A"),
                "SliceLocation": getattr(ds, "SliceLocation", "N/A"),
                "StudyDate": getattr(ds, "StudyDate", "N/A"),
                "StudyTime": getattr(ds, "StudyTime", "N/A"),
                "SeriesTime": getattr(ds, "SeriesTime", "N/A"),
                "Modality": getattr(ds, "Modality", "N/A"),
                "Rows": getattr(ds, "Rows", "N/A"),
                "Columns": getattr(ds, "Columns", "N/A"),
            }
            filas.append(fila)
        df = pd.DataFrame(filas)
        df.to_csv(nombre_csv, index=False, encoding="utf-8")
        print(f"Información DICOM exportada a CSV: {nombre_csv}")

class ProcesadorImagen:
    def aplicar_zoom_y_dibujo(self, img_2d_uint8: np.ndarray, factor_zoom: float, x_min: int, y_min: int, x_max: int, y_max: int):
        if img_2d_uint8 is None: return None
        img_original = img_2d_uint8.copy() 
        img_con_dibujo = img_original.copy()
        cv2.rectangle(img_con_dibujo, (x_min, y_min), (x_max, y_max), 255, 2)
        img_recortada = img_original[y_min:y_max, x_min:x_max]
        if img_recortada.size == 0:
            print("Coordenadas de recorte no válidas o fuera de rango.")
            return None
        h_orig_recorte, w_orig_recorte = img_recortada.shape
        w_new = int(w_orig_recorte * factor_zoom)
        h_new = int(h_orig_recorte * factor_zoom)
        img_zoom_recorte = cv2.resize(img_recortada, (w_new, h_new), interpolation=cv2.INTER_LINEAR)
        cv2.imshow("Original con cuadro de recorte", img_con_dibujo) 
        nombre_ventana_zoom = f"ZOOM x{factor_zoom} del recorte"
        cv2.imshow(nombre_ventana_zoom, img_zoom_recorte)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        nombre_archivo = f"output_zoom_{factor_zoom}x.png"
        cv2.imwrite(nombre_archivo, img_zoom_recorte)
        print(f"Imagen con zoom/recorte guardada como '{nombre_archivo}'.")
        return img_zoom_recorte
    def aplicar_segmentacion_binaria(self, img_2d_uint8: np.ndarray, umbral: int):
        if img_2d_uint8 is None: return None
        (T, imagen_segmentada) = cv2.threshold(img_2d_uint8, umbral, 255, cv2.THRESH_BINARY)
        nombre_ventana = f"Segmentación Binaria con Umbral {umbral}"
        cv2.imshow(nombre_ventana, imagen_segmentada)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        nombre_archivo = f"output_segmentacion_{umbral}.png"
        cv2.imwrite(nombre_archivo, imagen_segmentada)
        print(f"Imagen segmentada guardada como '{nombre_archivo}'.")
        return imagen_segmentada
    def aplicar_transformacion_morfologica(self, img_binaria: np.ndarray, operacion: str, kernel_size: int):
        if img_binaria is None or img_binaria.dtype != np.uint8 or len(img_binaria.shape) != 2: 
            print("La imagen de entrada debe ser binaria (uint8) y 2D.")
            return None
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        operacion = operacion.upper()
        nombre_op = ""
        if operacion == "EROSION":
            imagen_morfologica = cv2.erode(img_binaria, kernel, iterations=1)
            nombre_op = "Erosión"
        elif operacion == "DILATACION":
            imagen_morfologica = cv2.dilate(img_binaria, kernel, iterations=1)
            nombre_op = "Dilatación"
        else:
            print(f"Operación '{operacion}' no reconocida.")
            return None
        nombre_ventana = f"Resultado - {nombre_op} (Kernel: {kernel_size})"
        cv2.imshow(nombre_ventana, imagen_morfologica)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        nombre_archivo = f"output_morfologia_{nombre_op.lower()}_k{kernel_size}.png"
        cv2.imwrite(nombre_archivo, imagen_morfologica)
        print(f"Imagen morfológica guardada como '{nombre_archivo}'.")
        return imagen_morfologica