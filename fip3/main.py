import cv2, numpy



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


def are_matched(imges: list[cv2.Mat], templates: list[cv2.Mat], method: int, match_level: int):
    return [
        cv2.minMaxLoc(cv2.matchTemplate(img, template, method))[1] > match_level 
        for img, template in zip(imges, templates)
    ]


def write_circle(img: cv2.Mat, split: list[int], green: bool):
    radius = 10
    color = (0, 255, 0) if green else (0, 0, 255)
    pos = (split[0] + split[4]) // 2 - radius, (split[1] + split[5]) // 2 - radius
    cv2.circle(img, center=pos, radius=radius, color=color, thickness=-1)


def read_results(filename):
    with open(filename, 'r') as file:
        return [bool(int(line.strip())) for line in file]


def main(crop_level, match_algorithm, match_limit, test_count):
    cords = make_splits("parking_map.txt")
    empty_spots = crop_spots(extract_spots(cv2.imread("empty_lot.jpg", 1), cords), crop_level)
    empty_count, full_count, empty_err, full_err = 0, 0, 0, 0
    for i in range(1, test_count + 1):
        test_lot = cv2.imread(f"test_images/test{i}.jpg", 1)
        test_spots = extract_spots(test_lot, cords)
        results = are_matched(test_spots, empty_spots, match_algorithm, match_limit) 
        for idx, res in enumerate(results):
            write_circle(test_lot, cords[idx], res)
        cv2.imshow(f"Test Parking Lot {i}", test_lot)
        while (True):
            if cv2.waitKey(1000) == ord('q'):
                break
        expected_results = read_results(f"test_images/test{i}.txt")
        for res, exp in zip(results, expected_results):
            empty_count += 1*(not exp)
            full_count += 1*exp
            empty_err += 1*(not exp and not res)
            full_err += 1*(exp and res)
    accuracy = 1 - (empty_err + full_err) / (empty_count + full_count)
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
    main(crop_level=3, match_algorithm=cv2.TM_CCORR_NORMED, match_limit=0.984, test_count=15)
