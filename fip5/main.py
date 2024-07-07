import cv2, numpy, time



def get_cascades(names: list[str]):
    return [cv2.CascadeClassifier(f"haarcascades/{name}.xml") for name in names]


def get_offsets(rects: list):
    x, y, w, h = rects[0]
    for rect in rects[1:]:
        x += rect[0]
        y += rect[1]
        w, h = rect[2], rect[3]
    return x, y, w, h


def get_roi(frame: cv2.Mat, rects: list):
    x, y, w, h = get_offsets(rects)
    return frame[y:y+h, x:x+w]


def is_overlapping(rect1, rect2):
    x1, y1, w1, h1 = rect1
    x2, y2, w2, h2 = rect2
    x1_br, y1_br = x1 + w1, y1 + h1
    x2_br, y2_br = x2 + w2, y2 + h2
    if x1 >= x2_br or x2 >= x1_br or y1 >= y2_br or y2 >= y1_br:
        return False
    return True


def skip_overlapping(detections: list):
    new_detections = list()
    for detection in detections:
        add_to_new = True
        for new_detection in new_detections:
            if is_overlapping(detection[0], new_detection[0]):
                add_to_new = False
                break
        if add_to_new:
            new_detections.append(detection)
    return new_detections


def detect_cascades(roi, cascades: list[cv2.CascadeClassifier], **options):
    count = options.pop("count")
    min_value = options.pop("min_value", 0)
    non_overlapping = options.pop("non_overlapping", False)
    detections = list()
    for cascade in cascades:
        ldetections, _, lweights = cascade.detectMultiScale3(roi, outputRejectLevels = True, **options)
        detections.extend([(detection, weight) for detection, weight in zip(ldetections, lweights)])
    detections = sorted(detections, key=lambda x: x[1], reverse=True)
    if non_overlapping:
        detections = skip_overlapping(detections)
    return [detection[0] for detection in detections[:count] if detection[1] >= min_value]


def detect_circles(roi, **options):
    count = options.pop("count")
    circles = cv2.HoughCircles(roi, cv2.HOUGH_GRADIENT, **options)
    if circles is None:
        return list()
    circles = sorted(circles[0], key=lambda x: x[1], reverse=True)[:count]
    return numpy.uint32(numpy.round(circles))


def draw_rect(frame: cv2.Mat, rects: list, out_color, in_color):
    offsets = get_offsets(rects)
    cv2.rectangle(frame, offsets, out_color, 12)
    cv2.rectangle(frame, offsets, in_color, 4)


def draw_circle(frame: cv2.Mat, rects: list, circle, out_color, in_color):
    c_x, c_y, r = circle
    offsets = get_offsets(rects)
    cv2.circle(frame, (offsets[0] + c_x, offsets[1] + c_y), r, out_color, 9)
    cv2.circle(frame, (offsets[0] + c_x, offsets[1] + c_y), r, in_color, 3)


def main(**kwargs):
    face_cascades = get_cascades(kwargs["face_cascades"])
    smile_cascades = get_cascades(kwargs['smile_cascades'])
    eye_cascades = get_cascades(kwargs['eye_cascades'])
    video_cap = cv2.VideoCapture(0)
    frame_count, total_time = 0, 0
    while True:
        ret, frame = video_cap.read()
        if not ret or cv2.waitKey(kwargs["playback_speed"]) == ord('q'):
            break
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gauss_ksize, gauss_sigma = kwargs["gauss_ksize"], kwargs["gauss_sigma"]
        prepared_frame = cv2.GaussianBlur(gray_frame, (gauss_ksize, gauss_ksize), gauss_sigma)
        time_start = time.time()
        faces = detect_cascades(prepared_frame, face_cascades, **kwargs["face_options"])
        total_time += time.time() - time_start
        for face in faces:
            draw_rect(frame, [face], (200, 0, 200), (200, 200, 0))
            bottom_face = [face[0], face[1] + face[3] // 2, face[2], face[3] // 2]
            top_face = [face[0], face[1], face[2], face[3] // 2]
            bottom_face_roi = get_roi(prepared_frame, [bottom_face])
            top_face_roi = get_roi(prepared_frame, [top_face])
            time_start = time.time()
            smiles = detect_cascades(bottom_face_roi, smile_cascades, **kwargs["smile_options"])
            total_time += time.time() - time_start
            for smile in smiles:
                draw_rect(frame, [bottom_face, smile], (0, 0, 200), (200, 0, 0))
            time_start = time.time()
            eyes = detect_cascades(top_face_roi, eye_cascades, **kwargs["eye_options"])
            total_time += time.time() - time_start
            for eye in eyes:
                draw_rect(frame, [top_face, eye], (200, 0, 0), (0, 200, 0))
                eye_roi = get_roi(prepared_frame, [top_face, eye])
                time_start = time.time()
                circles = detect_circles(eye_roi, **kwargs["pupil_options"])
                total_time += time.time() - time_start
                for circle in circles:
                    draw_circle(frame, [top_face, eye], circle, (0, 255, 0), (0, 0, 255))
        cv2.imshow("Frame", frame)
        frame_count += 1
    print(f"Average detection time per frame: {total_time/frame_count:.3f}s")


if __name__ == '__main__':
    face_cascades = ["face1", "face2", "faceprofile"]
    face_options = {
        'count': 1, 
        'scaleFactor': 1.1, 'minNeighbors': 1,
        'minSize': (100, 100), 'maxSize': (200, 200),
    }
    smile_cascades = ["smile"]
    smile_options = {
        'count': 1, 'min_value': 0.5,
        'scaleFactor': 1.1, 'minNeighbors': 5,
        'minSize': (100, 50), 'maxSize': (200, 50),
    }
    eye_cascades = ["eyeleft", "eyeright", "eye"]
    eye_options = {
        'count': 2, "non_overlapping": True,
        'scaleFactor': 1.1, 'minNeighbors': 1,
        'minSize': (40, 20), 'maxSize': (60, 30),
    }
    pupil_options = {
        'count': 1,
        'dp': 1, 'minDist': 9999,
        'param1': 120, 'param2': 13,
        'minRadius': 5, 'maxRadius': 20,
    }
    main(
        playback_speed = 25,
        gauss_ksize = 1, gauss_sigma = 1,
        face_cascades = face_cascades,
        smile_cascades = smile_cascades,
        eye_cascades = eye_cascades,
        face_options = face_options,
        smile_options = smile_options,
        eye_options = eye_options,
        pupil_options = pupil_options,
    )
