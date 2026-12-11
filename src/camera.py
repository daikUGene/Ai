import base64

import cv2


class CameraCaptureError(RuntimeError):
    pass


class Camera:
    def __init__(self, device_index: int = 0, max_dimension: int = 1280) -> None:
        self._device_index = device_index
        self._max_dimension = max_dimension

    def capture_data_url(self) -> str:
        try:
            capture = cv2.VideoCapture(self._device_index)
        except cv2.error as error:
            raise CameraCaptureError("Unable to initialize the camera") from error

        try:
            if not capture.isOpened():
                raise CameraCaptureError(
                    f"Unable to open camera device {self._device_index}"
                )

            success, frame = capture.read()
            if not success or frame is None:
                raise CameraCaptureError("Unable to capture an image from the camera")

            height, width = frame.shape[:2]
            largest_dimension = max(height, width)
            if largest_dimension > self._max_dimension:
                scale = self._max_dimension / largest_dimension
                frame = cv2.resize(
                    frame,
                    (max(1, round(width * scale)), max(1, round(height * scale))),
                    interpolation=cv2.INTER_AREA,
                )

            success, encoded_image = cv2.imencode(
                ".jpg",
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 85],
            )
            if not success:
                raise CameraCaptureError("Unable to encode the camera image")

            encoded = base64.b64encode(encoded_image.tobytes()).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"
        except cv2.error as error:
            raise CameraCaptureError("Unable to process the camera image") from error
        finally:
            capture.release()
