import cv2, numpy, math



def order_points(pts):
    pts = numpy.array(pts)
    rect = numpy.zeros((4, 2), dtype = "float32")
    summ = pts.sum(axis = 1)
    rect[0] = pts[numpy.argmin(summ)]
    rect[2] = pts[numpy.argmax(summ)]
    diff = numpy.diff(pts, axis = 1)
    rect[1] = pts[numpy.argmin(diff)]
    rect[3] = pts[numpy.argmax(diff)]
    return rect


def point_transform(image: cv2.Mat, split: list[int]):
    pts = list(map(float, split))
    pts = [((pts[idx]), pts[idx + 1]) for idx in range(0, 8, 2)]
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    wA = numpy.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    wB = numpy.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxW = max(int(wA), int(wB))
    hA = numpy.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    hB = numpy.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxH = max(int(hA), int(hB))
    dst_arr = [[0, 0], [maxW - 1, 0], [maxW - 1, maxH - 1], [0, maxH - 1]]
    dst = numpy.array(dst_arr, dtype = "float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (maxW, maxH))


def make_splits(filename: str):
    with open(filename, 'r') as file:
        return [list(map(int, line.strip().split(" "))) for line in file]


def triangle_volume(p1: tuple, p2: tuple, p3: tuple):
    a = math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
    b = math.sqrt((p2[0] - p3[0]) ** 2 + (p2[1] - p3[1]) ** 2)
    c = math.sqrt((p3[0] - p1[0]) ** 2 + (p3[1] - p1[1]) ** 2)
    s = (a + b + c) / 2
    return math.sqrt(s * (s - a) * (s - b) * (s - c))


def get_limits(splits: list, edge_limit, consider_size):
    sizes = [ 
        triangle_volume((split[0], split[1]), (split[2], split[3]), (split[4], split[5])) 
        + triangle_volume((split[0], split[1]), (split[6], split[7]), (split[4], split[5])) 
        for split in splits
    ]
    avg = numpy.average(sizes)
    return [ int(((size - (1 - consider_size) * (size - avg)) / avg) * edge_limit) for size in sizes]


def extract_spots(img: cv2.Mat, splits: list):
    return [point_transform(img, split) for split in splits]


def crop_spots(imges: list[cv2.Mat], crop_level: int):
    cropped_spots = list()
    for img in imges:
        height, width = img.shape[0], img.shape[1]
        width_offset, height_offset = int(width / (crop_level * 2)), int(height / (crop_level * 2))
        top_left, bottom_right = (width_offset, height_offset), (width - width_offset, height - height_offset)
        cropped_spots.append(img[top_left[1]:bottom_right[1], top_left[0]:bottom_right[0]])
    return cropped_spots


def find_canny(img: cv2.Mat, treshold: tuple, gauss_ksize, gauss_sigma, _):
    if gauss_ksize is not None:
        img = cv2.GaussianBlur(img, gauss_ksize, sigmaX=gauss_sigma[0], sigmaY=gauss_sigma[1])
    return cv2.Canny(img, treshold[0], treshold[1])


def find_sobel(img: cv2.Mat, treshold: tuple, gauss_ksize, gauss_sigma, ksize):
    if gauss_ksize is not None:
        img = cv2.GaussianBlur(img, gauss_ksize, sigmaX=gauss_sigma[0], sigmaY=gauss_sigma[1])
    sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=ksize)
    sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=ksize)
    edges = cv2.magnitude(sobel_x, sobel_y)
    return cv2.threshold(edges, treshold[0], treshold[1], cv2.THRESH_BINARY)[1]


def find_values(imges: list[cv2.Mat], method, treshold, gauss_ksize, gauss_sigma, sobel_ksize):
    return [
        cv2.countNonZero(method(img, treshold, gauss_ksize, gauss_sigma, sobel_ksize)) 
        for img in [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in imges]
    ]


def write_values(img: cv2.Mat, split: list[int], green: bool, number: int, limit: int):
    text_offset = (27, 10)
    color = (0, 255, 0) if green else (0, 0, 255)
    cv2.line(img, (split[6], split[7]), (split[0], split[1]), color, 2)
    for i in range(0, 6, 2):
        cv2.line(img, (split[i], split[i + 1]), (split[i + 2], split[i + 3]), color, 2)
    pos = ((split[0] + split[4]) // 2 - text_offset[0], (split[1] + split[5]) // 2 - text_offset[1])
    cv2.putText(img, str(number), pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    pos2 = (pos[0], pos[1] + 3 * text_offset[1])
    cv2.putText(img, str(limit), pos2, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 0, 0), 2)


def get_brightness(img: cv2.Mat):
    return cv2.mean(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))[0]


def get_avg_brightness(imges: list[cv2.Mat]):
    return numpy.average([get_brightness(img) for img in imges])


def apply_brightness_adjustment(edge_limits, brightness, avg_brightness, coef_value):
    adjustment = max(min(brightness / avg_brightness, coef_value), 1 / coef_value)
    return [int(adjustment * limit) for limit in edge_limits]


def read_results(filename):
    with open(filename, 'r') as file:
        return [bool(int(line.strip())) for line in file]


def predictLBPHLabel(faceRecognizer: cv2.face.LBPHFaceRecognizer, img: cv2.Mat):
    gray = cv2.cvtColor(cv2.resize(img, (80, 80)), cv2.COLOR_BGR2GRAY)
    label, _ = faceRecognizer.predict(gray)
    return label


def getBinaryResult(faceRecognizer, img, result, edgeLower, edgeUpper):
    if result > edgeUpper or result < edgeLower:
        return result > edgeUpper
    label = predictLBPHLabel(faceRecognizer, img)
    if label > -1:
        return label == 1
    return result > (edgeUpper + edgeLower // 2)


def main(**kwargs):
    faceRecognizer = cv2.face.LBPHFaceRecognizer.create()
    faceRecognizer.read('model.yml')
    print("Model loaded :)")
    cords = make_splits("parking_map.txt")
    edge_limits_lower = get_limits(cords, kwargs['edge_limit_lower'], kwargs['consider_size'])
    edge_limits_upper = get_limits(cords, kwargs['edge_limit_upper'], kwargs['consider_size'])
    test_lots = [cv2.imread(f"test_images/test{i}.jpg", 1) for i in range(1, kwargs['test_count'] + 1)]
    if 'brightness_value' in kwargs and kwargs['brightness_value'] != 1:
        avg_brightness = get_avg_brightness(test_lots)
    empty_count, full_count, empty_err, full_err = 0, 0, 0, 0
    for i in range(0, kwargs['test_count']):
        test_spots = extract_spots(test_lots[i], cords)
        test_edge_limits_lower = edge_limits_lower
        test_edge_limits_upper = edge_limits_upper
        if 'brightness_value' in kwargs and kwargs['brightness_value'] != 1:
            test_edge_limits_lower = apply_brightness_adjustment(
                test_edge_limits_lower, get_brightness(test_lots[i]), 
                avg_brightness, kwargs['brightness_value']
            )
            test_edge_limits_upper = apply_brightness_adjustment(
                test_edge_limits_upper, get_brightness(test_lots[i]), 
                avg_brightness, kwargs['brightness_value']
            )
        if 'crop_level' in kwargs and kwargs['crop_level'] > 1:
            test_spots = crop_spots(test_spots, kwargs['crop_level'])
        results = find_values(
            test_spots,
            kwargs['algorithm'],
            kwargs['treshold'], 
            kwargs['gauss_ksize'], 
            kwargs['gauss_sigma'], 
            kwargs['sobel_ksize']
        )
        binary_results = [
            getBinaryResult(
                faceRecognizer, test_spots[idx], result,
                edge_limits_lower[idx], 
                edge_limits_upper[idx],
            ) for idx, result in enumerate(results)
        ]
        for idx, res in enumerate(binary_results):
            write_values(test_lots[i], cords[idx], not res, results[idx], test_edge_limits_upper[idx])
        if kwargs['show']:
            cv2.imshow(f"Test Parking Lot {i}", test_lots[i])
            while (True):
                if cv2.waitKey(1000) == ord('q'):
                    break
        expected_results = read_results(f"test_images/test{i + 1}.txt")
        for res, exp in zip(binary_results, expected_results):
            empty_count += 1*(not exp)
            full_count += 1*exp
            empty_err += 1*(not exp and res)
            full_err += 1*(exp and not res)
    accuracy = 1 - (empty_err + full_err) / (empty_count + full_count)
    print(f"Empty Err: {empty_err}")
    print(f"Full Err: {full_err}")
    print(f"Accuracy: {(accuracy * 100):.4f} %")
    try:
        true_positives = full_count - full_err
        precision = true_positives / (true_positives + full_err)
        recall = true_positives / (true_positives + empty_err)
        f1_score = 2 * (precision * recall) / (precision + recall)
        print(f"F1-score: {f1_score:.6f}")
    except ZeroDivisionError:
        pass


if __name__ == "__main__":
    main(
        test_count = 24, show = True,
        algorithm = find_sobel, brightness_value = 2,
        edge_limit_upper = 3000, edge_limit_lower = 500,
        consider_size = 0.75,
        treshold = (40, 60),
        gauss_ksize = (5, 5), gauss_sigma = (3, 3), 
        sobel_ksize = 3
    )
