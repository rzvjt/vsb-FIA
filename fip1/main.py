import cv2


def exercise():
    cap = cv2.VideoCapture(0) 
    if not cap.isOpened():
        print("Error opening video")
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('edges.mp4', fourcc, fps, (width, height), isColor=False) 
    while True:
        if cv2.waitKey(1) == ord('q'):
            break
        _, frame = cap.read()
        canny = cv2.Canny(frame, 60, 120)
        out.write(canny)
        cv2.imshow('frame', canny)
    cv2.destroyAllWindows()
    cap.release()
    out.release()
    

if __name__ == '__main__':
    exercise()
