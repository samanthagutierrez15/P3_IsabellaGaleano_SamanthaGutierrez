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
    
class EstudioImagenologico:
    def __init__(self, matriz_3d: np.ndarray, metadatos_estudio: dict):
        self.matriz_3d = matriz_3d
        self.forma = self.matriz_3d.shape  # (Z, Y, X)
        self.study_date = metadatos_estudio.get('Study Date', 'N/A')
        self.study_time = metadatos_estudio.get('Study Time', 'N/A')
        self.modality = metadatos_estudio.get('Study Modalilty', 'N/A')
        self.description = metadatos_estudio.get('Study Description', 'N/A')
        self.series_time = metadatos_estudio.get('Series Time', 'N/A')
        self.pixel_spacing = metadatos_estudio.get('Pixel Spacing', [1.0, 1.0])
        self.slice_thickness = metadatos_estudio.get('Slice Thickness', 1.0)
        self.tiempo_duracion = self._calcular_duracion()
        self.indice_corte_actual = self.forma[0] // 2
        self.imagen_asociada = self.matriz_3d[self.indice_corte_actual, :, :]
        self.procesador = ProcesadorImagen()
    def _parse_dicom_time(self, time_str: str, date_str: str):
        if time_str == 'N/A' or date_str == 'N/A':
            return None
        time_str_simple = time_str.split('.')[0].ljust(6, '0') 
        datetime_str = f"{date_str}{time_str_simple}"
        try:
            return datetime.strptime(datetime_str, '%Y%m%d%H%M%S')
        except ValueError:
            return None
    def _calcular_duracion(self) -> str:
        study_dt = self._parse_dicom_time(self.study_time, self.study_date)
        series_dt = self._parse_dicom_time(self.series_time, self.study_date)
        if study_dt and series_dt:
            delta: timedelta = abs(series_dt - study_dt)
            return str(delta) 
        else:
            return "Cálculo no disponible (Metadatos incompletos)"
    def _normalizar_y_convertir_a_uint8(self, image_2d: np.ndarray) -> np.ndarray:
        img_min = image_2d.min()
        img_max = image_2d.max()
        if img_max == img_min:
            normalized_img = np.zeros_like(image_2d, dtype=np.float32)
        else:
            normalized_img = (image_2d - img_min) / (img_max - img_min)
        
        final_img_uint8 = (normalized_img * 255).astype(np.uint8)
        return final_img_uint8
    def mostrar_cortes_3d(self):
        import matplotlib.pyplot as plt
        Z, Y, X = self.forma
        corte_transversal = self.matriz_3d[Z // 2, :, :]
        corte_coronal = self.matriz_3d[:, Y // 2, :]
        corte_sagital = self.matriz_3d[:, :, X // 2]
        transversal_cv = self._normalizar_y_convertir_a_uint8(corte_transversal)
        coronal_cv = self._normalizar_y_convertir_a_uint8(corte_coronal)
        sagital_cv = self._normalizar_y_convertir_a_uint8(corte_sagital)
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle(f"Estudio: {self.description} | Duración: {self.tiempo_duracion}")
        axes[0].imshow(transversal_cv, cmap='gray')
        axes[0].set_title('Transversal (Axial)')
        axes[1].imshow(coronal_cv, cmap='gray')
        axes[1].set_title('Coronal')
        axes[2].imshow(sagital_cv, cmap='gray')
        axes[2].set_title('Sagital')
        plt.show()
    def ejecutar_zoom_y_dibujo(self, factor_zoom, x_min, y_min, x_max, y_max):
        img_uint8 = self._normalizar_y_convertir_a_uint8(self.imagen_asociada)
        return self.procesador.aplicar_zoom_y_dibujo(img_uint8, factor_zoom, x_min, y_min, x_max, y_max)
    def ejecutar_segmentacion(self, umbral):
        img_uint8 = self._normalizar_y_convertir_a_uint8(self.imagen_asociada)
        return self.procesador.aplicar_segmentacion_binaria(img_uint8, umbral)
    def ejecutar_morfologia(self, img_binaria, operacion, kernel_size):
        return self.procesador.aplicar_transformacion_morfologica(img_binaria, operacion, kernel_size)
    
class GestorAplicacion:
    def __init__(self):
        self.almacen_estudios = {}
        self.estudio_activo= None
        self.ultima_imagen_segmentada = None 
    def agregar_estudio(self, estudio: EstudioImagenologico):
        clave = estudio.description 
        self.almacen_estudios[clave] = estudio
        self.estudio_activo = estudio
        print(f"\nEstudio '{clave}' almacenado y establecido como activo.")
    def listar_estudios(self):
        print("\nEstudios almacenados")
        if not self.almacen_estudios:
            print("No hay estudios cargados.")
            return
        for i, (clave, estudio) in enumerate(self.almacen_estudios.items()):
            activo = " (ACTIVO)" if estudio is self.estudio_activo else ""
            print(f"[{i+1}] - {clave} ({estudio.modality}) {activo}")        
    def seleccionar_estudio(self, clave_o_indice: str):
        claves = list(self.almacen_estudios.keys())
        try:
            indice = int(clave_o_indice) - 1
            clave = claves[indice]
        except:
            clave = clave_o_indice

        if clave in self.almacen_estudios:
            self.estudio_activo = self.almacen_estudios[clave]
            print(f"Estudio '{clave}' seleccionado activo.")
        else:
            print(f"El estudio con clave '{clave}' no está en el almacén.")
    def ejecutar_menu(self):
        while True:
            print("Menú DICOM y OpenCV")
            print("Estudio activo: " + (self.estudio_activo.description if self.estudio_activo else "N/A"))
            print("1. Cargar nuevo DICOM")
            print("2. Seleccionar estudio almacenado")
            print("3. Visualizar cortes 3D")
            print("4. Aplicar ZOOM/Recorte y dibujo de recuadro")
            print("5. Segmentación binaria")
            print("6. Transformación morfológica")
            print("7. Exportar estudio activo a NIFTI")
            print("8. Mostrar metadatos del estudio")
            print("9. Extraer información en Dataframes y guardarlo")
            print("10. Salir")
            opcion = input("Ingrese opción: ")
            if opcion == '1':
                ruta = input("Ingrese la ruta completa de la carpeta DICOM (datos/datos/...): ")
                gestor = GestorDICOM(ruta)
                if gestor.cargar_archivos() > 0:
                    gestor.extraer_metadatos_estudio()
                    gestor.reconstruir_3d()
                    estudio = EstudioImagenologico(gestor.matriz_3d, gestor.metadatos_estudio)
                    self.agregar_estudio(estudio)
            elif opcion == '2':
                self.listar_estudios()
                if self.almacen_estudios:
                    clave_o_indice = input("Ingrese número o nombre del estudio a seleccionar: ")
                    self.seleccionar_estudio(clave_o_indice)
            elif opcion == '3':
                if self.estudio_activo:
                    self.estudio_activo.mostrar_cortes_3d()
                else: print("Cargue o seleccione un estudio.")
            elif opcion == '4':
                if self.estudio_activo:
                    try:
                        f = float(input("Ingrese factor de zoom (2.0 para el doble): "))
                        x1 = int(input("X inicial del rectángulo: "))
                        y1 = int(input("Y inicial del rectángulo: "))
                        x2 = int(input("X final del rectángulo: "))
                        y2 = int(input("Y final del rectángulo: "))
                        self.estudio_activo.ejecutar_zoom_y_dibujo(f, x1, y1, x2, y2)
                    except ValueError: print("Use números.")
                else: print("Cargue o seleccione un estudio.")
            elif opcion == '5':
                if self.estudio_activo:
                    try:
                        umbral = int(input("Ingrese umbral de segmentación (0-255): "))
                        self.ultima_imagen_segmentada = self.estudio_activo.ejecutar_segmentacion(umbral)
                        print("Resultado guardado para transformación morfológica.")
                    except ValueError: print("Use un número entero.")
                else: print("Cargue o seleccione un estudio.")
            elif opcion == '6': 
                if self.ultima_imagen_segmentada is not None:
                    try:
                        op = input("Ingrese la operación (EROSION o DILATACION): ").upper()
                        k = int(input("Ingrese tamaño del kernel (3, 5, 7): "))
                        self.estudio_activo.ejecutar_morfologia(self.ultima_imagen_segmentada, op, k)
                    except ValueError: print("Use números enteros.")
                else: print("Primero ejecute la segmentación")
            elif opcion == '7':
                if self.estudio_activo:
                    nombre = input("Ingrese nombre base para el archivo NIFTI (no extensión): ")
                    temp_gestor = GestorDICOM("") 
                    temp_gestor.matriz_3d = self.estudio_activo.matriz_3d 
                    temp_gestor.exportar_a_nifti(nombre)
                else: print("Cargue o seleccione un estudio.")
            elif opcion == '8':
                if self.estudio_activo:
                    print("\nMetadatos estudio activo")
                    print(f"Descripción: {self.estudio_activo.description}")
                    print(f"Modalidad: {self.estudio_activo.modality}")
                    print(f"Fecha: {self.estudio_activo.study_date} | Hora: {self.estudio_activo.study_time}")
                    print(f"Duración del Estudio: {self.estudio_activo.tiempo_duracion}")
                    print(f"Forma de la Matriz 3D: {self.estudio_activo.forma}")
                else: print("Cargue o seleccione un estudio.")
            elif opcion == '9':
                ruta = input("Ingrese la ruta completa de la carpeta DICOM (datos/datos/...): ")
                gestor = GestorDICOM(ruta)
                if gestor.cargar_archivos() > 0:
                    gestor.extraer_metadatos_estudio()
                    gestor.reconstruir_3d()
                    nombre_csv = input("Nombre para el CSV de metadatos (ej: estudio1.csv): ")
                    gestor.exportar_info_a_csv(nombre_csv)
                    estudio = EstudioImagenologico(gestor.matriz_3d, gestor.metadatos_estudio)
                    self.agregar_estudio(estudio)
            elif opcion == '10':
                print("Ha salido del programa")
                break
            else:
                print("No válido")
            time.sleep(1)