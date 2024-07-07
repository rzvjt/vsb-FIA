import cv2, numpy
from pynput.mouse import Button, Controller
from PIL import ImageGrab
import time, math

SCALING_FACTOR = 0.18
MUL = 1 / SCALING_FACTOR
MATCH_VALUE = 0.95
PF = 1
MOVE_FACTOR = 2


def get_distance(a, b):
    if a is None or b is None:
        return math.inf  
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2) 


def get_pos(templates: list, screen):
    for template in templates:
        result = cv2.matchTemplate(screen, template, cv2.TM_CCORR_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
        if max_val > MATCH_VALUE:
            return (
                (max_loc[0] + template.shape[1] / 2) * MUL, 
                (max_loc[1] + template.shape[0] / 2) * MUL,
            )
    return None


def get_screen():
    screen = cv2.cvtColor(numpy.array(ImageGrab.grab(bbox=None)), cv2.COLOR_BGR2GRAY)
    screen = cv2.resize(screen, (0, 0), fx=SCALING_FACTOR, fy=SCALING_FACTOR)
    return screen


if __name__ == '__main__':
    mouse = Controller()
    duck1 = cv2.imread("duck.png", 0)
    duck1 = cv2.resize(duck1, (0, 0), fx=SCALING_FACTOR, fy=SCALING_FACTOR)
    duck2 = cv2.imread("duck2.png", 0)
    duck2 = cv2.resize(duck2, (0, 0), fx=SCALING_FACTOR, fy=SCALING_FACTOR)
    duck3 = cv2.imread("duck3.png", 0)
    duck3 = cv2.resize(duck3, (0, 0), fx=SCALING_FACTOR, fy=SCALING_FACTOR)
    duck4 = cv2.imread("duck4.png", 0)
    duck4 = cv2.resize(duck4, (0, 0), fx=SCALING_FACTOR, fy=SCALING_FACTOR)
    templates = [duck1, duck2, duck3, duck4]
    while(True):
        if cv2.waitKey(1) == ord('q'):
            break
        pos1 = get_pos(templates, get_screen())
        pos2 = get_pos(templates, get_screen())
        if get_distance(pos2, pos1) < (templates[0].shape[1] / MOVE_FACTOR):
            mouse.position = (pos2[0] + PF * (pos2[0] - pos1[0]), pos2[1] + PF * (pos2[1] - pos1[1]))
            (2*pos2[0] - pos1[0], 2*pos2[1] - pos1[1])
            mouse.press(Button.left)
            mouse.release(Button.left)
            time.sleep(0.35)
