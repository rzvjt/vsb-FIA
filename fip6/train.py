import cv2, numpy, os, random, time


def getImagesLabels(directoryName: str, label: int) -> list:
    return [
        (cv2.imread(f"{directoryName}/{filename}", cv2.IMREAD_GRAYSCALE), label)
        for filename in os.listdir(directoryName)
    ]


def main(**kwargs):
    time_start = time.time()
    data = getImagesLabels("free", 0)
    data.extend(getImagesLabels("full", 1))
    random.seed(13)
    random.shuffle(data)
    data = data[: len(data)]
    images = numpy.array([tup[0] for tup in data])
    labels = numpy.array([tup[1] for tup in data])
    face_recognizer = cv2.face.LBPHFaceRecognizer.create(
        radius = kwargs['radius'], 
        neighbors = kwargs['neighbors'], 
        grid_x = kwargs['grid_x'], 
        grid_y = kwargs['grid_y'], 
        threshold = kwargs['threshold']
    )
    face_recognizer.train(images, labels)
    face_recognizer.write('model.yml')
    print(f"Training time: {time.time() - time_start:.3f}s")


if __name__ == '__main__':
    main(
        radius = 2,
        neighbors = 10,
        grid_x = 8, 
        grid_y = 8, 
        threshold = 1000
    )
