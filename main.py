import threading

import cv2
import numpy as np


def red_color_mask():
    cap = cv2.VideoCapture(0)
    while True:
        flag, frame = cap.read()
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_skin = np.array([0, 30, 60])
        upper_skin = np.array([20, 150, 255])
        mask = cv2.inRange(hsv, lower_skin, upper_skin)
        res = frame.copy()
        res[mask != 0] = [0, 0, 255]
        cv2.imshow('frame', res)
        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def gradient_green_mask():
    cap = cv2.VideoCapture(0)
    while True:
        flag, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kern = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        img = cv2.filter2D(gray, kernel=kern, ddepth=-1)
        frame = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        frame[img >= 100] = [0, 255, 0]
        cv2.imshow('frame', frame)
        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def threshold_mask(threshold, mode):
    cap = cv2.VideoCapture(0)
    while True:
        flag, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, threshold, 255, mode)
        #cv2.imshow('frame', frame)
        #cv2.imshow('gray', gray)
        cv2.imshow('thresholded', thresh)
        thresh_color = np.zeros_like(frame)
        if mode == cv2.THRESH_TOZERO:
            #больше threshold тогда неизменяется, а если меньше то 0
            mask = thresh > 0
            thresh_color[mask, 1] = thresh[mask]
        elif mode == cv2.THRESH_TRUNC:
            # больше threshold тогда threshold, а если меньше тогда неизменяется
            mask = thresh == threshold
            thresh_color[mask, 1] = thresh[mask]
        elif mode == cv2.THRESH_BINARY:
            # больше threshold тогда maxvalue, а если меньше тогда 0
            thresh_color[thresh == 255] = [0, 255, 0]
        elif mode == cv2.THRESH_BINARY_INV:
            #больше threshold тогда 0, а если меньше тогда maxvalue
            thresh_color[thresh == 255] = [0, 255, 0]
        elif mode == cv2.THRESH_TOZERO_INV:
            # больше threshold тогда 0, а если меньше то неизменяется
            mask = thresh > 0
            thresh_color[mask, 1] = thresh[mask]

        cv2.imshow('thresholded_green', thresh_color)
        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def adaptive_threshold_mask(c :int, maxvalue:int, calculate_method, threshold_method, block_size: int):
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img = cv2.adaptiveThreshold(gray, maxvalue, calculate_method, threshold_method, block_size, c)
        colored_img = np.zeros_like(frame)
        mask = img > 0
        colored_img[mask, 0] = img[mask]
        cv2.imshow('frame', img)
        cv2.imshow('colored', colored_img)
        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def range_stuff():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        upper = np.array([50, 50, 50])
        lower = np.array([0, 0, 0])
        upper2 = np.array([255, 255, 255])
        lower2 = np.array([120, 141, 141])
        mask = cv2.inRange(frame, lower, upper)
        mask2 = cv2.inRange(frame, lower2, upper2)
        frame[mask != 0] = [255, 0, 0]
        frame[mask2 != 0] = [0, 255, 0]
        cv2.imshow('frame', frame)
        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def erode_mask():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        kern = np.ones((5, 5), np.uint8)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) # value of pixel compaires with value of threshold - C
        thresh = cv2.adaptiveThreshold(src=frame, maxValue=255, blockSize=3, C=0, adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresholdType=cv2.THRESH_BINARY)
        kern = np.ones((3, 3), np.uint8)
        frame = cv2.erode(frame, kern)
        eroded = cv2.erode(thresh, kern)
        cv2.imshow('erode', frame)
        cv2.imshow('thresh', thresh)
        cv2.imshow('eroded', eroded)
        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def cleaned_threshold_mask():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thresh = cv2.adaptiveThreshold(src=gray, maxValue=255, adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresholdType=cv2.THRESH_BINARY, blockSize=3, C=7)
        kern = np.ones((5, 5), np.uint8)
        cleaned_thresh = cv2.erode(src=thresh, kernel=kern, iterations=1)
        mask = cleaned_thresh > 0
        frame = np.zeros_like(frame)
        frame[mask == 0] = [255, 0, 0]
        cv2.imshow('cleaned_thresh', cleaned_thresh)
        cv2.imshow('thresh', thresh)
        cv2.imshow('frame', frame)
        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def bright_picture():
    frame = cv2.imread('pictures/girl.jpg')
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(src=gray, maxValue=255, adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   thresholdType=cv2.THRESH_BINARY, blockSize=3, C=-1)
    kern = np.ones((5, 5), np.uint8)
    bright = cv2.dilate(src=thresh, kernel=kern, iterations=1)
    cv2.imshow('initial', frame)
    cv2.imshow('thresh', thresh)
    cv2.imshow('bright', bright)
    cv2.waitKey(0)


def dilate_mask():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thresh = cv2.adaptiveThreshold(src=gray, maxValue=255, adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresholdType=cv2.THRESH_BINARY, blockSize=3, C=-2)
        kern = np.ones((3, 3), np.uint8)
        ready = cv2.dilate(src=thresh, kernel=kern, iterations=1)
        cv2.imshow('initial', frame)
        cv2.imshow('thresh', thresh)
        cv2.imshow('ready', ready)
        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def ultra_cleaned_mask():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thresh = cv2.adaptiveThreshold(src=gray, maxValue=255, C=-1,  adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresholdType=cv2.THRESH_BINARY, blockSize=3)
        kern = np.ones((3, 3), np.uint8)
        ready = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kern)
        cv2.imshow('initial', frame)
        cv2.imshow('thresh', thresh)
        cv2.imshow('ready', ready)
        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def contour_search():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        inv_thresh = cv2.adaptiveThreshold(src=blur, maxValue=255, adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresholdType=cv2.THRESH_BINARY_INV, blockSize=11, C=2)
        kern = np.ones((5, 5), np.uint8)
        thresh = cv2.morphologyEx(inv_thresh, cv2.MORPH_CLOSE, kern)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kern)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 3000:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)


        cv2.imshow('frame', frame)
        cv2.imshow('thresh', thresh)
        cv2.imshow('blur', blur)
        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    #adaptive_threshold_mask(0, 255, cv2.ADAPTIV    E_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 3)#ADAPTIVE_THRESH_GAUSSIAN_C
    #range_stuff()
    #cleaned_threshold_mask()
    #contour_search()
    #erode_mask()


    # 0 - 255
    # считываем изображение с камеры 3d
    # переводим это в grayscale 1d 0 - черный, 255 - белый
    # threshold = 100, maxvalue = 255, 220
    # threshold_binary значение пискселя < threshold = 0, > maxvalue
    # threshold_binary_inv значение пикселя < threshold = maxvalue, а наборот 0
    # erode 3x3
    # 100 150 130
    # 111 100 200
    # 111 234 213

    # 0.6 0.12 0.6
    # 0.12 0.26 0.12
    # 0.6 0.12 0.6
    contour_search()



    # значение пикселя умножается на вес пикселя,


    #adaptive threshold source=grayscale, maxvalue, window, gauss

    # когда значения пикселя либо 0 либо 255 это бинарное ищобраэжение
    #threshold_mask()
    #erode_mask()