import cv2, numpy, dlib



def get_cascades(names: list[str]):
    return [cv2.CascadeClassifier(f"cascades/{name}.xml") for name in names]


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


def detect_landmarks(frame: cv2.Mat, rect, predictor):    
    dlib_rect = dlib.rectangle(
        left=int(rect[0]), 
        top=int(rect[1]), 
        right=int(rect[0]+rect[2]), 
        bottom=int(rect[1]+rect[3])
    )
    landmarks = predictor(frame, dlib_rect)
    landmarks_points = []
    for n in range(68):
        x = landmarks.part(n).x
        y = landmarks.part(n).y
        landmarks_points.append((x, y))
    return landmarks_points


def draw_landmarks(frame: cv2.Mat, landmarks: list):
    for point in landmarks:
        cv2.circle(frame, point, 1, (0, 255, 0), -1)


def euclidean_distance(point1, point2):
    return numpy.linalg.norm(numpy.array(point1) - numpy.array(point2))


def is_eye_open(eye_points, threshold):
    p1, p2, p3, p4, p5, p6 = eye_points
    vertical_distance = (euclidean_distance(p2, p6) + euclidean_distance(p3, p5))
    horizontal_distance = 2 * euclidean_distance(p1, p4)
    ear = vertical_distance / horizontal_distance
    return ear > threshold


def main(**kwargs):
    dlib_predictor = dlib.shape_predictor('models/dlib_shape_predictor_68_face_landmarks.dat')
    face_cascades = get_cascades(kwargs["face_cascades"])
    recent_results = [0] * kwargs['recent_frame_count']
    expected_results = [0] * kwargs['test_range']
    with open(f'videos/anomal_hd_30fps_0{kwargs["test_number"]}/anot.txt') as result_file:
        for line in result_file:
            a, b = line.strip().split(" ")
            for i in range(int(a), int(b)):
                expected_results[i] = 1
    opened_count, closed_count, opened_err, closed_err = 0, 0, 0, 0
    for img_number in range(kwargs['start'], kwargs['test_range']):
        image_name = f'videos/anomal_hd_30fps_0{kwargs["test_number"]}/img{img_number:06d}.jpg'        
        frame = cv2.imread(image_name)
        if frame is None:
            continue
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gauss_ksize, gauss_sigma = kwargs["gauss_ksize"], kwargs["gauss_sigma"]
        prepared_frame = cv2.GaussianBlur(gray_frame, (gauss_ksize, gauss_ksize), gauss_sigma)
        faces = detect_cascades(prepared_frame, face_cascades, **kwargs["face_options"])
        for face in faces:
            draw_rect(frame, [face], (200, 0, 200), (200, 200, 0))
            landmarks_list = detect_landmarks(gray_frame, face, dlib_predictor)
            draw_landmarks(frame, landmarks_list)
            left_eye_points = landmarks_list[36:42]
            right_eye_points = landmarks_list[42:48]
            rightEye = is_eye_open(left_eye_points, kwargs["eye_open_threshold"])
            leftEye = is_eye_open(right_eye_points, kwargs["eye_open_threshold"])
            isCurrClosed = not leftEye and not rightEye
            recent_results = recent_results[1:] + [int(isCurrClosed)]
            print(f"{img_number}/{kwargs['test_range']}: {recent_results}", end='\r')
            areClosed = sum(recent_results) >= kwargs['recent_match']
            if areClosed:
                cv2.putText(
                    frame, "EYES CLOSED",
                    (face[0], face[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, (0, 0, 255), 2
                )
            opened_count += 1*(not expected_results[img_number])
            closed_count += 1*expected_results[img_number]
            opened_err += 1*(not expected_results[img_number] and areClosed)
            closed_err += 1*(expected_results[img_number] and not areClosed)
        if kwargs['show']:
            cv2.imshow("Frame", frame)
            if cv2.waitKey(kwargs["playback_speed"]) == ord('q'):
                break
    cv2.destroyAllWindows()
    accuracy = 1 - (opened_err + closed_err) / (opened_count + closed_count)
    print(f"Opened Err: {opened_err}")
    print(f"Closed Err: {closed_err}")
    print(f"Accuracy: {(accuracy * 100):.4f} %")
    try:
        true_positives = closed_count - closed_err
        precision = true_positives / (true_positives + closed_err)
        recall = true_positives / (true_positives + opened_err)
        f1_score = 2 * (precision * recall) / (precision + recall)
        print(f"F1-score: {f1_score:.6f}")
    except ZeroDivisionError:
        pass


if __name__ == '__main__':
    face_cascades = ["lbpcascade"]
    face_options = {
        'count': 1, 
        'scaleFactor': 1.03, 'minNeighbors': 7,
        'minSize': (125, 125), 'maxSize': (550, 550),
    }
    main(
        start = 1, show = True,
        test_number = 2, test_range = 7896, # 6109
        playback_speed = 2,
        gauss_ksize = 3, gauss_sigma = 2.5,
        face_cascades = face_cascades,
        face_options = face_options,
        eye_open_threshold = 0.25,
        recent_frame_count = 5,
        recent_match = 4,
    )
