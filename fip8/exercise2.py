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


def main(**kwargs):
    face_cascades = get_cascades(kwargs["face_cascades"])
    face_cascades_src = get_cascades(kwargs["face_cascades_src"])
    src = cv2.imread(kwargs['src_image'])
    src_face = detect_cascades(src, face_cascades_src, **kwargs["face_options_src"])
    src_roi = get_roi(src, src_face)
    video_cap = cv2.VideoCapture("video.avi")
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
            face_roi = get_roi(frame, [face])
            x, y, w, h = face
            center_face = (w // 2, h // 2)
            src_face_mask = numpy.ones((h, w, 3), dtype=numpy.uint8) * 255
            src_resized = cv2.resize(src_roi, (w, h))
            clone = cv2.seamlessClone(src_resized, face_roi, src_face_mask, center_face, kwargs['clone_type'])
            frame[y:y+h, x:x+w] = clone
        cv2.imshow("Frame", frame)
        frame_count += 1
    print(f"Average detection time per frame: {total_time/frame_count:.3f}s")


if __name__ == '__main__':
    face_cascades = ["lbpcascade", "faceprofile"]
    face_options = {
        'count': 1, 
        'scaleFactor': 1.05, 'minNeighbors': 5,
        'minSize': (250, 250), 'maxSize': (330, 330),
    }
    face_cascades_src = ["lbpcascade", "face2", "faceprofile"]
    face_options_src = {
        'count': 1, 
        'scaleFactor': 1.01, 'minNeighbors': 3,
        'minSize': (400, 400), 'maxSize': (530, 530),
    }
    main(
        playback_speed = 2, src_image = "man.jpeg",
        gauss_ksize = 3, gauss_sigma = 2,
        face_cascades = face_cascades,
        face_options = face_options,
        face_options_src = face_options_src,
        face_cascades_src = face_cascades_src,
        clone_type = cv2.MONOCHROME_TRANSFER,
    )
