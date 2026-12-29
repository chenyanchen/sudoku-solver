# Sudoku Solver

Reads a Sudoku puzzle from an image and shows a solution; the uploader corrects any digit read wrongly.

## Puzzle

**Grid**:
The square of cells a **puzzle** is laid out in, as an image shows it.
_Avoid_: board, table

**Size**:
The number of cells along one side of a **grid**: 9 for a 9×9.
_Avoid_: size for a length in pixels (that is a side)

**Box**:
One of the equal rectangles the thicker lines divide a **grid** into: 3×3 cells in a 9×9, 4×4 in a 16×16, two rows of three in a 6×6.
_Avoid_: block, region, subgrid

**Digit**:
The value a cell can hold, from 1 to the **size** of its **grid**. In a 16×16, 10 to 16 may be printed as the letters A to G and are digits all the same.
_Avoid_: number, symbol, letter

**Givens**:
The **digits** entered in a **grid** as the image shows them, whether printed with the **puzzle** or filled in by a player: an image often does not tell the two apart. **Pencil marks** and the sums of a killer's cages are not givens.
_Avoid_: clues, numbers

**Blank**:
A cell without a given. It may still hold **pencil marks**.
_Avoid_: empty cell

**Pencil mark**:
A small **digit** a player notes in a cell as one it might hold.
_Avoid_: candidate (a digit the solver has not ruled out), note

**Puzzle**:
A set of **givens** together with the rules its **solution** must keep.
_Avoid_: board, grid (for this meaning)

**Variant**:
A **puzzle** whose rules differ from the classic ones, such as killer or jigsaw. Its **givens** are read like any other's.

**Solution**:
A full **grid** that keeps every given and the rules of the **puzzle**; the classic rules repeat no **digit** in a row, column or box. A puzzle may have none, one, or several.

**Unique puzzle**:
A **puzzle** with exactly one **solution**.
_Avoid_: unique reading, solved (for this meaning)

**Ambiguous puzzle**:
A **puzzle** with more than one **solution**. It is still solvable: any of its solutions answers it.
_Avoid_: multiple solutions error, unsolved

**Unsolvable puzzle**:
A **puzzle** with no **solution**. **Conflicts** are one cause of it, not the only one.
_Avoid_: invalid, no solution (as a status)

**Conflict**:
Two equal **givens** in one row, column or box. The site marks them for the uploader to check: a **misread**, or a player's mistake read exactly.

## Recognition

**Recognition**:
The whole way from an image to a **reading**. It ends there: solving comes after it and never chooses, scores or changes a reading.
_Avoid_: OCR, detection; recognition for reading the digits alone

**Grid CNN**:
The model that finds the **grid** in an image: its **corners** in **reading order** and its **size**, or that there is none. One model finds grids of every size.
_Avoid_: detector, Corner CNN (corners are only a part of what it finds)

**Digit CNN**:
The model that reads the cells of a **grid** found by the **Grid CNN**: a **digit** or a **blank** for each. One model reads 6×6, 9×9 and 16×16 grids.
_Avoid_: OCR, OCR model, CNN (both models are CNNs)

**Corners**:
The four outer corners of a **grid** in an image, in **reading order**.

**Reading order**:
The order of a **grid's** **corners** as someone reading its **digits** sees them: top left, top right, bottom right, bottom left, however the image is turned.
_Avoid_: orientation (the EXIF tag of a photo)

**Reading**:
The **givens** recognized in one image. Whether its **puzzle** is unique, ambiguous or unsolvable is no measure of it.
_Avoid_: result, recognition result

**Exact reading**:
A **reading** that matches the image in every cell. This is the only measure of **recognition**.
_Avoid_: correct reading, solved (for this meaning)

**Misread**:
A cell whose **reading** differs from the image, a missed or invented given included. An exact reading can be of an **ambiguous puzzle**, and a reading with a misread can still have a **solution**.
_Avoid_: recognition error used for "ambiguous"

## Site

**Upload**:
An image a visitor gave the site to read.

**Correction**:
The **givens** as edited by the uploader for a **reading**.

**Solved upload**:
An **upload** whose latest **reading** has a **solution** and was not corrected.

**Solve rate**:
The share of distinct **uploads** that are **solved uploads**. It tells how the site serves its visitors, not how exact its **recognition** is.
_Avoid_: accuracy

## Training data

**Label**:
The **givens** of a training or test image, transcribed from the image by a person. It has at least one **solution**; several are allowed when the **puzzle** itself is ambiguous.

**Reviewed corners**:
The **corners** of a **grid** as checked by a person. Every training image needs them.
_Avoid_: predicted corners (a model's guess, never training data)

**Synthetic image**:
A generated image of a **puzzle**, with known **corners** and **givens**. Used only for training, never to choose or release a model.

**Release gate**:
The labeled images of which a model must give an **exact reading**, every one, before it can be released.

**Test set**:
Labeled images kept apart from training and from the **release gate**, used only to report how a model does on images it has never been tuned on.
_Avoid_: validation set (a slice of the training images)
