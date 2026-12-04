# The OpenCV functions recognizer/src calls: all that the Wasm build contains.

core = {
    '': ['bitwise_not', 'bitwise_or', 'rotate'],
    'Algorithm': [],  # base class of CLAHE
}
imgproc = {
    '': [
        'adaptiveThreshold', 'approxPolyDP', 'arcLength', 'connectedComponentsWithStats', 'contourArea',
        'createCLAHE', 'cvtColor', 'dilate', 'erode', 'findContours', 'GaussianBlur', 'getPerspectiveTransform',
        'isContourConvex', 'morphologyEx', 'resize', 'threshold', 'warpPerspective',
    ],
    'CLAHE': ['apply'],
}
white_list = makeWhiteList([core, imgproc])  # noqa: F821 (defined by the generator that runs this)
