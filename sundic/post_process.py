################################################################################
# This file contains the post processing functions for the sun-dic analysis.
# The functions are used to process the results returned by the sun-dic Digital
# Image Correlation (DIC) analysis.
##
# Author: G Venter
# Date: 2024/06/05
################################################################################
from enum import IntEnum

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from scipy.interpolate import NearestNDInterpolator, RectBivariateSpline
from skimage import morphology

import sundic.settings as sdset
import sundic.sundic as sdic
import sundic.util.datafile as dataFile
from sundic.util.savitsky_golay import sgolay2d

# --------------------------------------------------------------------------------------------


class DispComp(IntEnum):
    """
    Enumeration representing different components used for displacementfields.

    Attributes:
        - X_DISP (int): The X component.
        - Y_DISP (int): The Y component.
        - Z_DISP (int): The Z component.
        - DISP_MAG (int): The magnitude component.
    """

    X_DISP = (3, "X Displacement")
    Y_DISP = (4, "Y Displacement")
    Z_DISP = (5, "Z Displacement")
    DISP_MAG = (6, "Displacement Magnitude")

    # Add a display name to the enumeration
    def __new__(cls, value, display_name=None):
        obj = int.__new__(cls, value)
        obj._value_ = value
        obj.display_name = display_name
        return obj


class StrainComp(IntEnum):
    """
    Enumeration representing different components used for strain fields.

    Attributes:
        - X_STRAIN (int): The X component.
        - Y_STRAIN (int): The Y component.
        - SHEAR_STRAIN (int): The shear component.
        - VM_STRAIN (int): The Von Mises component.
    """

    X_STRAIN = (3, "X Strain")
    Y_STRAIN = (4, "Y Strain")
    SHEAR_STRAIN = (5, "Shear Strain")
    VM_STRAIN = (6, "Von Mises Strain")

    # Add a display name to the enumeration
    def __new__(cls, value, display_name=None):
        obj = int.__new__(cls, value)
        obj._value_ = value
        obj.display_name = display_name
        return obj


class CompID(IntEnum):
    """
    Enumeration representing different components used for displacement and strain fields.

    Attributes:
        - XCoordID (int): The X coordinate.
        - YCoordID (int): The Y coordinate.
        - XDispID (int): The X displacement.
    """

    XCoordID = (0, "X Coordinate")
    YCoordID = (1, "Y Coordinate")
    SSSizeID = 2  # The subset size
    ShapeFnID = 3  # The shape function - 0 = affine, 1 = quadratic
    CZNSSDID = 4  # The CZNSSD value for the subset
    XDispID = (
        5  # The x-displacement of the subset point - start of x model coefficients
    )
    YDispID = (
        11  # The y-displacement of the subset point - start of y model coefficients
    )

    # Add a display name to the enumeration
    def __new__(cls, value, display_name=None):
        obj = int.__new__(cls, value)
        obj._value_ = value
        obj.display_name = display_name
        return obj


# --------------------------------------------------------------------------------------------
def getDisplacements(resultsFile, imgPair, dilation=0, smoothWindow=0, smoothOrder=2):
    """
    Calculate and return the displacements based on the results file created by
    SUN-DIC.

    Parameters:
     - resultsFile (string): Results file from sundic.
     - imgPair (int): Zero based image pair to post-process for displacement values.
                    Use -1 for final/last pair.
     - dilation (int, optional): Number of pixels to dilate the NaN mask around automatically
                    detected features (eg holes). Default is 0.
     - smoothWindow (int, optional): Size of the window sisze used for the Savitzky-Golay
        smoothing.  Must be an odd number and a value of 0 indicates no smoothing.
        Default is 0.
     - smoothOrder (int, optional): Order of the Savitzky-Golay smoothing polynomial.
        Default is 2.

    Returns:
     - ndarray: Array of displacements.  The columns are as follows:
            - Column 0: x coordinate of the subset point.
            - Column 1: y coordinate of the subset point.
            - Column 2: z coordinate - 0's for now.
            - Column 3: x displacement component.
            - Column 4: y displacement component.
            - Column 5: z displacement component - 0's for now.
            - Column 6: displacement magnitude.
    - nRows: int.  The number of rows of subsets.
    - nCols: int.  The number of columns of subsets.

    Raises:
     - ValueError: If an invalid shapeFns argument is provided.
    """
    # Load the results file and unpack the data
    inFile = dataFile.DataFile.openReader(resultsFile)

    # Ingore the heading
    _, _, setDict = inFile.readHeading()
    settings = sdset.Settings.fromMsgPackDict(setDict)

    # Get the stepsize
    stepSize = settings.StepSize

    # Get the data
    subSetPnts = inFile.readSubSetData(imgPair)

    # Close the file
    inFile.close()

    # Setup a results array
    nSubSets = subSetPnts.shape[0] * subSetPnts.shape[1]
    results = np.zeros((nSubSets, 7))

    # Store the x and y coordinates of the subset points in the 1st and 2nd
    # columns of the results array
    results[:, CompID.XCoordID] = subSetPnts[:, :, CompID.XCoordID].reshape(
        nSubSets, order="F"
    )
    results[:, CompID.YCoordID] = subSetPnts[:, :, CompID.YCoordID].reshape(
        nSubSets, order="F"
    )

    # Store the x displacement component
    results[:, DispComp.X_DISP] = subSetPnts[:, :, CompID.XDispID].reshape(
        nSubSets, order="F"
    )

    # Get the y displacement component based on the shape functions used
    results[:, DispComp.Y_DISP] = subSetPnts[:, :, CompID.YDispID].reshape(
        nSubSets, order="F"
    )

    # Calculate the displacement magnitude and store in the correct column of the
    # results array
    results[:, DispComp.DISP_MAG] = np.sqrt(
        results[:, DispComp.X_DISP] ** 2 + results[:, DispComp.Y_DISP] ** 2
    )

    # If smoothing is requested, apply Savitzky-Golay smoothing
    nRows = subSetPnts.shape[0]
    nCols = subSetPnts.shape[1]
    if smoothWindow > 0:
        results[:, DispComp.X_DISP] = _smoothResults_(
            nRows,
            nCols,
            stepSize,
            results,
            DispComp.X_DISP,
            smoothWindow=smoothWindow,
            smoothOrder=smoothOrder,
        )
        results[:, DispComp.Y_DISP] = _smoothResults_(
            nRows,
            nCols,
            stepSize,
            results,
            DispComp.Y_DISP,
            smoothWindow=smoothWindow,
            smoothOrder=smoothOrder,
        )
        results[:, DispComp.DISP_MAG] = _smoothResults_(
            nRows,
            nCols,
            stepSize,
            results,
            DispComp.DISP_MAG,
            smoothWindow=smoothWindow,
            smoothOrder=smoothOrder,
        )

    # Apply dilation of NaN mask if required
    # Start by getting the current NaN mask based on the displacement magnitude values
    if dilation > 0:
        disk = morphology.disk(1)
        rsltX = results[:, DispComp.X_DISP].reshape(nRows, nCols, order="F")
        rsltY = results[:, DispComp.Y_DISP].reshape(nRows, nCols, order="F")
        rsltMag = results[:, DispComp.DISP_MAG].reshape(nRows, nCols, order="F")
        maskX = np.isnan(rsltX)
        maskY = np.isnan(rsltY)
        maskMag = np.isnan(rsltMag)
        grownMaskX = ndimage.binary_dilation(maskX, iterations=dilation, structure=disk)
        grownMaskY = ndimage.binary_dilation(maskY, iterations=dilation, structure=disk)
        grownMaskMag = ndimage.binary_dilation(
            maskMag, iterations=dilation, structure=disk
        )
        rsltX[grownMaskX] = np.nan
        rsltY[grownMaskY] = np.nan
        rsltMag[grownMaskMag] = np.nan
        results[:, DispComp.X_DISP] = rsltX.reshape(nSubSets, order="F")
        results[:, DispComp.Y_DISP] = rsltY.reshape(nSubSets, order="F")
        results[:, DispComp.DISP_MAG] = rsltMag.reshape(nSubSets, order="F")

    return results, nRows, nCols


# --------------------------------------------------------------------------------------------
def getCznssd(resultsFile, imgPair):
    """
    Calculate and return the Cznssd values for each subset based on the results file created by
    SUN-DIC.

    Parameters:
     - resultsFile (string): Results file from sundic.
     - imgPair (int): Zero based image pair to post-process for displacement values.
                    Use -1 for final/last pair.

    Returns:
     - ndarray: Array of Cznssd values.  The columns are as follows:
            - Column 0: x coordinate of the subset point.
            - Column 1: y coordinate of the subset point.
            - Column 2: z coordinate - 0's for now.
            - Column 3: Cznssd values.
    - nRows: int.  The number of rows of subsets.
    - nCols: int.  The number of columns of subsets.
    """
    # Load the results file and unpack the data
    inFile = dataFile.DataFile.openReader(resultsFile)

    # Ingore the heading
    _, _, _ = inFile.readHeading()

    # Get the data
    subSetPnts = inFile.readSubSetData(imgPair)

    # Close the file
    inFile.close()

    # Setup a results array
    nRows = subSetPnts.shape[0]
    nCols = subSetPnts.shape[1]
    nSubSets = subSetPnts.shape[0] * subSetPnts.shape[1]
    results = np.zeros((nSubSets, 4))

    # Store the x and y coordinates of the subset points in the 1st and 2nd
    # columns of the results array
    results[:, CompID.XCoordID] = subSetPnts[:, :, CompID.XCoordID].reshape(
        nSubSets, order="F"
    )
    results[:, CompID.YCoordID] = subSetPnts[:, :, CompID.YCoordID].reshape(
        nSubSets, order="F"
    )

    # Store the Cznssd component
    results[:, -1] = subSetPnts[:, :, CompID.CZNSSDID].reshape(nSubSets, order="F")
    results[:, -1][results[:, -1] == sdic.IntConst.CNZSSD_MAX] = np.nan

    return results, nRows, nCols


# --------------------------------------------------------------------------------------------
def getStrains(resultsFile, imgPair, dilation=0, smoothWindow=9, smoothOrder=2):
    """
    Calculate and return the strains based on the subset points and coefficients.  For now only
    Engineering Strain is calculated.

    Parameters:
     - resultsFile (string): Results file from sundic.
     - imgPair (int): Zero based image pair to post-process for displacement values.
                    Use -1 for final/last pair.
     - dilation (int, optional): Number of pixels to dilate the NaN mask around automatically
                    detected features (eg holes). Default is 0.
     - smoothWindow (int, optional): Size of the window sisze used for the Savitzky-Golay
        smoothing.  Must be an odd number larger than 0.  Default is 9.
     - smoothOrder (int, optional): Order of the Savitzky-Golay smoothing polynomial.
        Default is 2.

    Returns:
     - ndarray: Array of displacements.  The columns are as follows:
            - Column 0: x coordinate of the subset point.
            - Column 1: y coordinate of the subset point.
            - Column 2: z coordinate - 0's for now.
            - Column 3: x strain component.
            - Column 4: y strain component.
            - Column 5: xy/shear strain component.
            - Column 6: Von Mises strain.
    - nRows: int.  The number of rows of subsets.
    - nCols: int.  The number of columns of subsets.

    Raises:
     - ValueError: If an invalid smoothFactor argument is provided.
    """

    # Make sure the smoothFactor is larger than zero
    if smoothWindow <= 0:
        raise ValueError("smoothWindow must be larger than zero.")

    # Load the results file to get the stepSize
    inFile = dataFile.DataFile.openReader(resultsFile)

    # Ingore the heading
    _, _, setDict = inFile.readHeading()
    settings = sdset.Settings.fromMsgPackDict(setDict)

    # Get the stepsize
    stepSize = settings.StepSize

    # Close the file
    inFile.close()

    # Get the displacements - no smoothing yet
    disp, nRows, nCols = getDisplacements(resultsFile, imgPair, smoothWindow=0)

    # Setup a results array
    results = np.zeros((nRows * nCols, 7))

    # Store the x and y coordinates of the subset points in the 1st and 2nd
    # columns of the results array
    results[:, CompID.XCoordID] = disp[:, CompID.XCoordID]
    results[:, CompID.YCoordID] = disp[:, CompID.YCoordID]

    # Apply Savitzky-Golay smoothing with gradient calculation
    dudy, dudx = _smoothResults_(
        nRows,
        nCols,
        stepSize,
        disp,
        DispComp.X_DISP,
        smoothWindow=smoothWindow,
        smoothOrder=smoothOrder,
        derivative="both",
    )
    dvdy, dvdx = _smoothResults_(
        nRows,
        nCols,
        stepSize,
        disp,
        DispComp.Y_DISP,
        smoothWindow=smoothWindow,
        smoothOrder=smoothOrder,
        derivative="both",
    )

    # Store the strain components
    results[:, StrainComp.X_STRAIN] = dudx
    results[:, StrainComp.Y_STRAIN] = dvdy
    results[:, StrainComp.SHEAR_STRAIN] = 0.5 * (dudy + dvdx)
    results[:, StrainComp.VM_STRAIN] = np.sqrt(
        results[:, StrainComp.X_STRAIN] ** 2
        + results[:, StrainComp.Y_STRAIN] ** 2
        - results[:, StrainComp.X_STRAIN] * results[:, StrainComp.Y_STRAIN]
        + 3 * results[:, StrainComp.SHEAR_STRAIN] ** 2
    )

    # Apply dilation of NaN mask if required
    if dilation > 0:
        disk = morphology.disk(3)
        rsltX = results[:, StrainComp.X_STRAIN].reshape(nRows, nCols, order="F")
        rsltY = results[:, StrainComp.Y_STRAIN].reshape(nRows, nCols, order="F")
        rsltShear = results[:, StrainComp.SHEAR_STRAIN].reshape(nRows, nCols, order="F")
        rsltVM = results[:, StrainComp.VM_STRAIN].reshape(nRows, nCols, order="F")
        maskX = np.isnan(rsltX)
        maskY = np.isnan(rsltY)
        maskShear = np.isnan(rsltShear)
        maskVM = np.isnan(rsltVM)
        grownMaskX = ndimage.binary_dilation(maskX, iterations=dilation, structure=disk)
        grownMaskY = ndimage.binary_dilation(maskY, iterations=dilation, structure=disk)
        grownMaskShear = ndimage.binary_dilation(
            maskShear, iterations=dilation, structure=disk
        )
        grownMaskVM = ndimage.binary_dilation(
            maskVM, iterations=dilation, structure=disk
        )
        rsltX[grownMaskX] = np.nan
        rsltY[grownMaskY] = np.nan
        rsltShear[grownMaskShear] = np.nan
        rsltVM[grownMaskVM] = np.nan
        results[:, StrainComp.X_STRAIN] = rsltX.reshape(nRows * nCols, order="F")
        results[:, StrainComp.Y_STRAIN] = rsltY.reshape(nRows * nCols, order="F")
        results[:, StrainComp.SHEAR_STRAIN] = rsltShear.reshape(
            nRows * nCols, order="F"
        )
        results[:, StrainComp.VM_STRAIN] = rsltVM.reshape(nRows * nCols, order="F")

    return results, nRows, nCols


# --------------------------------------------------------------------------------------------
def plotAkazePoints(resultsFile, imgPair):
    inFile = dataFile.DataFile.openReader(resultsFile)
    _, _, setDict = inFile.readHeading()
    settings = sdset.Settings.fromMsgPackDict(setDict)
    inFile.close()

    imgSet = sdic._getImageList_(settings.ImageFolder)
    refIdx = (settings.DatumImage if settings.isAbsoluteStrategy()
              else settings.DatumImage + imgPair * settings.Increment)
    img = sdic.readImage(imgSet[refIdx], normalize8Bit=True)

    pts = np.load(f"{resultsFile}.akaze_{imgPair}.npy")
    fig, ax = plt.subplots()
    ax.imshow(img, cmap="gray")
    ax.scatter(pts[:, 0], pts[:, 1], s=20, c="r", marker="+")
    return fig

# --------------------------------------------------------------------------------------------
def plotDispContour(
    resultsFile,
    imgPair,
    dispComp=DispComp.DISP_MAG,
    alpha=0.75,
    plotImage=True,
    showPlot=True,
    fileName="",
    dilation=0,
    smoothWindow=0,
    smoothOrder=2,
    maxValue=None,
    minValue=None,
    return_fig=False,
):
    """
    Plot the displacement contour based on the subset points and coefficients.

    Parameters:
        - resultsFile (string): Results file from sundic.
        - imgPair (int): Zero based image pair to post-process for displacement values.
                    Use -1 for final/last pair.
        - dispComp (Comp, optional): Component of the displacement to plot.
                    Default is DispComp.DISP_MAG.
        - alpha (float, optional): Transparency of the contour plot. Default is 0.75.
        - plotImage (bool, optional): Flag to plot the image under the contour plot. Default is True.
        - showPlot (bool, optional): Flag to show the plot. Default is True.
        - fileName (str, optional): Name of the file to save the plot. Default is ''.
        - dilation (int, optional): Number of pixels to dilate the NaN mask around automatically
                    detected features (eg holes). Default is 0.
        - smoothWindow (int, optional): Size of the window size used for the Savitzky-Golay
          smoothing.  Must be an odd number and a value of 0 indicates no smoothing.
          Default is 0.
        - smoothOrder (int, optional): Order of the Savitzky-Golay smoothing polynomial.
          Default is 2.
        - maxValue (float, optional): Maximum value to plot.  Default is None.
        - minValue (float, optional): Minimum value to plot.  Default is None.

    Returns:
        - fig: The matplotlib plot object.

    Raises:
        - ValueError: If an invalid dispComp argument is provided.
    """

    # Get the displacement results
    results, nRows, nCols = getDisplacements(
        resultsFile,
        imgPair,
        smoothWindow=smoothWindow,
        smoothOrder=smoothOrder,
        dilation=dilation,
    )

    # Setup the plot arrays
    X = results[:, CompID.XCoordID].reshape(nCols, nRows) + results[
        :, DispComp.X_DISP
    ].reshape(nCols, nRows)
    Y = results[:, CompID.YCoordID].reshape(nCols, nRows) + results[
        :, DispComp.Y_DISP
    ].reshape(nCols, nRows)
    if dispComp == DispComp.DISP_MAG:
        Z = results[:, DispComp.DISP_MAG].reshape(nCols, nRows)
    elif dispComp == DispComp.X_DISP:
        Z = results[:, DispComp.X_DISP].reshape(nCols, nRows)
    elif dispComp == DispComp.Y_DISP:
        Z = results[:, DispComp.Y_DISP].reshape(nCols, nRows)
    else:
        raise ValueError("Invalid dispComp argument - use the Comp object.")

    # Apply maximum and minimum values if provided
    if maxValue:
        Z[Z > maxValue] = maxValue
    if minValue:
        Z[Z < minValue] = minValue

    # Get the settings object
    inFile = dataFile.DataFile.openReader(resultsFile)
    _, _, setDict = inFile.readHeading()
    settings = sdset.Settings.fromMsgPackDict(setDict)
    inFile.close()

    # Create figure object
    fig, ax = plt.subplots()

    # Read the image to plot on and plot
    if plotImage:
        imgSet = sdic._getImageList_(settings.ImageFolder)
        if imgPair == -1:
            imgPair = len(imgSet) - 1
        else:
            imgPair = imgPair + 1
        img = sdic.readImage(imgSet[imgPair], normalize8Bit=True)
        ax.imshow(img, zorder=1, cmap="gray", vmin=0, vmax=255)

    # Setup the contour plot and plot on top of the image
    contour = ax.contourf(X, Y, Z, alpha=alpha, zorder=2, cmap="jet")
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    fig.colorbar(contour, ax=ax)

    # Show and or save the plot
    if showPlot:
        plt.show()
    if fileName:
        plt.savefig(fileName)

    if return_fig:
        return fig


# --------------------------------------------------------------------------------------------
def plotStrainContour(
    resultsFile,
    imgPair,
    strainComp=StrainComp.VM_STRAIN,
    alpha=0.75,
    plotImage=True,
    showPlot=True,
    fileName="",
    dilation=0,
    smoothWindow=9,
    smoothOrder=2,
    maxValue=None,
    minValue=None,
    return_fig=False,
):
    """
    Plot the displacement contour based on the subset points and coefficients.

    Parameters:
        - resultsFile (string): Results file from sundic.
        - imgPair (int): Zero based image pair to post-process for displacement values.
                    Use -1 for final/last pair.
        - strainComp (Comp, optional): Component of the strain to plot.
                    Default is StrainComp.VM_STRAIN.
        - alpha (float, optional): Transparency of the contour plot. Default is 0.75.
        - plotImage (bool, optional): Flag to plot the image under the contour plot. Default is True.
        - showPlot (bool, optional): Flag to show the plot. Default is True.
        - fileName (str, optional): Name of the file to save the plot. Default is ''.
        - dilation (int, optional): Number of pixels to dilate the mask around automatically
                    detected features (eg holes) where the results maybe of poor quality.
                    Default is 0 which means no dilation.
        - smoothWindow (int, optional): Size of the window size used for the Savitzky-Golay
          smoothing.  Must be an odd number larger than zero.  Default is 9.
        - smoothOrder (int, optional): Order of the Savitzky-Golay smoothing polynomial.
          Default is 2.
        - maxValue (float, optional): Maximum value to plot.  Default is None.
        - minValue (float, optional): Minimum value to plot.  Default is None.
        - return_fig (bool, optional): Flag to return the figure object. Default is False.

    Returns:
        - fig: The matplotlib plot object.

    Raises:
        - ValueError: If an invalid dispComp argument is provided.
    """

    # Get the strain results
    dispResults, nRows, nCols = getDisplacements(
        resultsFile, imgPair, smoothWindow=0, smoothOrder=2
    )
    results, nRows, nCols = getStrains(
        resultsFile,
        imgPair,
        smoothWindow=smoothWindow,
        smoothOrder=smoothOrder,
        dilation=dilation,
    )

    # Setup the plot arrays
    X = results[:, CompID.XCoordID].reshape(nCols, nRows) + dispResults[
        :, DispComp.X_DISP
    ].reshape(nCols, nRows)
    Y = results[:, CompID.YCoordID].reshape(nCols, nRows) + dispResults[
        :, DispComp.Y_DISP
    ].reshape(nCols, nRows)

    if strainComp == StrainComp.SHEAR_STRAIN:
        Z = results[:, StrainComp.SHEAR_STRAIN].reshape(nCols, nRows)
    elif strainComp == StrainComp.X_STRAIN:
        Z = results[:, StrainComp.X_STRAIN].reshape(nCols, nRows)
    elif strainComp == StrainComp.Y_STRAIN:
        Z = results[:, StrainComp.Y_STRAIN].reshape(nCols, nRows)
    elif strainComp == StrainComp.VM_STRAIN:
        Z = results[:, StrainComp.VM_STRAIN].reshape(nCols, nRows)
    else:
        raise ValueError("Invalid strainComp argument - use the Comp object.")

    # Apply maximum and minimum values if provided
    if maxValue:
        Z[Z > maxValue] = maxValue
    if minValue:
        Z[Z < minValue] = minValue

    # Get the settings object
    inFile = dataFile.DataFile.openReader(resultsFile)
    _, _, setDict = inFile.readHeading()
    settings = sdset.Settings.fromMsgPackDict(setDict)
    inFile.close()

    # Create figure object
    fig, ax = plt.subplots()

    # Read the image to plot on and plot
    if plotImage:
        imgSet = sdic._getImageList_(settings.ImageFolder)
        if imgPair == -1:
            imgPair = len(imgSet) - 1
        else:
            imgPair = imgPair + 1
        img = sdic.readImage(imgSet[imgPair], normalize8Bit=True)
        ax.imshow(img, zorder=1, cmap="gray", vmin=0, vmax=255)

    # Setup the contour plot and plot on top of the image
    contour = ax.contourf(X, Y, Z, alpha=alpha, zorder=2, cmap="jet")
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    fig.colorbar(contour, ax=ax)

    # Show and or save the plot
    if showPlot:
        plt.show()
    if fileName:
        plt.savefig(fileName)

    if return_fig:
        return fig


# --------------------------------------------------------------------------------------------
def plotZNCCContour(
    resultsFile,
    imgPair,
    alpha=0.75,
    plotImage=True,
    showPlot=True,
    fileName="",
    maxValue=None,
    minValue=None,
    return_fig=False,
):
    """
    Plot the displacement contour based on the subset points and coefficients.

    Parameters:
        - resultsFile (string): Results file from sundic.
        - imgPair (int): Zero based image pair to post-process for displacement values.
                    Use -1 for final/last pair.
        - alpha (float, optional): Transparency of the contour plot. Default is 0.75.
        - plotImage (bool, optional): Flag to plot the image under the contour plot. Default is True.
        - showPlot (bool, optional): Flag to show the plot. Default is True.
        - fileName (str, optional): Name of the file to save the plot. Default is ''.
        - maxValue (float, optional): Maximum value to plot.  Default is None.
        - minValue (float, optional): Minimum value to plot.  Default is None.
        - return_fig (bool, optional): Flag to return the figure object. Default is False.

    Returns:
        - fig: The matplotlib plot object.

    Raises:
        - ValueError: If an invalid dispComp argument is provided.
    """

    # Get the displacement results
    dispResults, nRows, nCols = getDisplacements(
        resultsFile, imgPair, smoothWindow=0, smoothOrder=2
    )
    Cznssd, nRows, nCols = getCznssd(resultsFile, imgPair)

    # Setup the plot arrays
    X = dispResults[:, CompID.XCoordID].reshape(nCols, nRows) + dispResults[
        :, DispComp.X_DISP
    ].reshape(nCols, nRows)
    Y = dispResults[:, CompID.YCoordID].reshape(nCols, nRows) + dispResults[
        :, DispComp.Y_DISP
    ].reshape(nCols, nRows)

    # Calculate the ZNCC form the stored Cznssd values
    Z = (1.0 - 0.5 * Cznssd[:, -1]).reshape(nCols, nRows)

    # Apply maximum and minimum values if provided
    if maxValue:
        Z[Z > maxValue] = maxValue
    if minValue:
        Z[Z < minValue] = minValue

    # Get the settings object
    inFile = dataFile.DataFile.openReader(resultsFile)
    _, _, setDict = inFile.readHeading()
    settings = sdset.Settings.fromMsgPackDict(setDict)
    inFile.close()

    # Create figure object
    fig, ax = plt.subplots()

    # Read the image to plot on and plot
    if plotImage:
        imgSet = sdic._getImageList_(settings.ImageFolder)
        if imgPair == -1:
            imgPair = len(imgSet) - 1
        else:
            imgPair = imgPair + 1
        img = sdic.readImage(imgSet[imgPair], normalize8Bit=True)
        ax.imshow(img, zorder=1, cmap="gray", vmin=0, vmax=255)

    # Setup the contour plot and plot on top of the image
    contour = ax.contourf(X, Y, Z, alpha=alpha, zorder=2, cmap="jet")
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    fig.colorbar(contour, ax=ax)

    # Show and or save the plot
    if showPlot:
        plt.show()
    if fileName:
        plt.savefig(fileName)

    if return_fig:
        return fig


# --------------------------------------------------------------------------------------------
def plotDispCutLine(
    resultsFile,
    imgPair,
    dispComp=DispComp.DISP_MAG,
    cutComp=CompID.YCoordID,
    cutValues=None,
    gridLines=True,
    showPlot=True,
    fileName="",
    dilation=0,
    smoothWindow=0,
    smoothOrder=2,
    interpolate=False,
    return_fig=False,
):
    """
    Plot a displacement cut line based on the subset points and coefficients.  The cut line
    is shown for the specified displacement component in specified direction.

    Parameters:
        - resultsFile (string): Results file from sundic.
        - imgPair (int): Zero based image pair to post-process for displacement values.
                    Use -1 for final/last pair.
        - dispComp (Comp, optional): Component of the displacement to plot.
            Default is DispComp.DISP_MAG.
        - cutComp (Comp, optional): Component of the cut line. Default is CompID.YCoordID.
        - cutValues (list, optional): List of values to plot the cut line at. Default is [0].
        - gridLines (bool, optional): Flag to plot grid lines. Default is True.
        - showPlot (bool, optional): Flag to show the plot. Default is True.
        - fileName (str, optional): Name of the file to save the plot. Default is ''.
        - dilation (int, optional): Number of pixels to dilate the NaN mask around automatically
                    detected features (eg holes). Default is 0.
        - smoothWindow (int, optional): Size of the window size used for the Savitzky-Golay
          smoothing.  Must be an odd number and a value of 0 indicates no smoothing.
          Default is 0.
        - smoothOrder (int, optional): Order of the Savitzky-Golay smoothing polynomial.
          Default is 2.
        - interpolate (bool, optional): Flag to interpolate the cut line. Default is False
          in which case the nearest neighbor is used.

    Returns:
        - fig: The matplotlib plot object.

    Raises:
        - ValueError: If an invalid dispComp or cutComp argument is provided.
    """

    # Get the displacement results
    results, nRows, nCols = getDisplacements(
        resultsFile,
        imgPair,
        smoothWindow=smoothWindow,
        smoothOrder=smoothOrder,
        dilation=dilation,
    )

    # Setup the y label based on the requested component
    ylabel = ""
    if dispComp == DispComp.DISP_MAG:
        ylabel = "Displacement Magnitude (pixels)"
    elif dispComp == DispComp.X_DISP:
        ylabel = "Displacement X (pixels)"
    elif dispComp == DispComp.Y_DISP:
        ylabel = "Displacement Y (pixels)"
    else:
        raise ValueError("Invalid dispComp argument - use the Comp object.")

    # Create the cutline plot
    fig, ax = _createCutLineGraph_(
        nCols,
        nRows,
        results[:, CompID.XCoordID],
        results[:, CompID.YCoordID],
        results[:, dispComp.value],
        cutValues,
        cutComp,
        ylabel,
        interpolate,
    )

    # Show gridlines if requested
    if gridLines:
        ax.grid()

    # Show and or save the plot
    if showPlot:
        plt.show()
    if fileName:
        plt.savefig(fileName)

    if return_fig:
        return fig


# --------------------------------------------------------------------------------------------
def plotStrainCutLine(
    resultsFile,
    imgPair,
    strainComp=StrainComp.VM_STRAIN,
    cutComp=CompID.YCoordID,
    cutValues=None,
    gridLines=True,
    showPlot=True,
    fileName="",
    dilation=0,
    smoothWindow=9,
    smoothOrder=2,
    interpolate=False,
    return_fig=False,
):
    """
    Plot a strain cut line based on the subset points and coefficients.  The cut line
    is shown for the specified strain component in the specified direction.

    Parameters:
        - resultsFile (string): Results file from sundic.
        - imgPair (int): Zero based image pair to post-process for displacement values.
                    Use -1 for final/last pair.
        - strainComp (Comp, optional): Component of the displacement to plot.
            Default is StrainComp.VM_STRAIN
        - cutComp (Comp, optional): Component of the cut line.
            Default is CompID.YCoordID
        - cutValues (list, optional): List of values to plot the cut line at. Default is [0].
        - gridLines (bool, optional): Flag to plot grid lines. Default is True.
        - showPlot (bool, optional): Flag to show the plot. Default is True.
        - fileName (str, optional): Name of the file to save the plot. Default is ''.
        - dilation (int, optional): Number of pixels to dilate the NaN mask around automatically
                    detected features (eg holes). Default is 0.
        - smoothWindow (int, optional): Size of the window sisze used for the Savitzky-Golay
          smoothing.  Must be an odd number and a value of 0 indicates no smoothing.
          Default is 9.
        - smoothOrder (int, optional): Order of the Savitzky-Golay smoothing polynomial.
          Default is 2.
        - interpolate (bool, optional): Flag to interpolate the cut line. Default is False.

    Returns:
        - fig: The matplotlib plot object.

    Raises:
        - ValueError: If an invalid dispComp or cutComp argument is provided.
    """

    # Get the strain results
    results, nRows, nCols = getStrains(
        resultsFile,
        imgPair,
        smoothWindow=smoothWindow,
        smoothOrder=smoothOrder,
        dilation=dilation,
    )

    # Setup the plot arrays
    ylabel = ""
    if strainComp == StrainComp.SHEAR_STRAIN:
        ylabel = "Strain (XY component)"
    elif strainComp == StrainComp.X_STRAIN:
        ylabel = "Strain (X component)"
    elif strainComp == StrainComp.Y_STRAIN:
        ylabel = "Strain (Y component)"
    elif strainComp == StrainComp.VM_STRAIN:
        ylabel = "Strain (Von Mises)"
    else:
        raise ValueError("Invalid strainComp argument - use the Comp object.")

    # Create the cutline plot
    fig, ax = _createCutLineGraph_(
        nCols,
        nRows,
        results[:, CompID.XCoordID],
        results[:, CompID.YCoordID],
        results[:, strainComp.value],
        cutValues,
        cutComp,
        ylabel,
        interpolate,
    )

    # Show gridlines if requested
    if gridLines:
        ax.grid()

    # Show and or save the plot
    if showPlot:
        plt.show()
    if fileName:
        plt.savefig(fileName)

    if return_fig:
        return fig


# --------------------------------------------------------------------------------------------
def _smoothResults_(
    nRows,
    nCols,
    stepSize,
    results,
    comp,
    smoothWindow=3,
    smoothOrder=2,
    derivative="none",
):
    """
    Smooths the results of a computation over a grid using Savitzky-Golay smoothing.

    Parameters:
        - nRows (int): The number of rows in the grid.
        - nCols (int): The number of columns in the grid.
        - stepSize (float): The step size of the subset grid.
        - results (ndarray): The results matrix from the DIC values.
        - comp (int): The component of the results to smooth.
        - smoothWindow (int, optional): The size of the smoothing window. Defaults to 3.
        - smoothOrder (int, optional): The order of the smoothing. Defaults to 2.
        - derivative (str, optional): The type of derivative to compute. Defaults to 'none'.

    Returns:
        - ndarray or tuple: The smoothed results or the derivatives,
          depending on the value of `derivative`.

    Raises:
        ValueError: If `smoothWindow` is not an odd number.
        ValueError: If `derivative` argument is invalid.
    """
    # Make sure the smoothWindow is odd and raise an exception if not
    if smoothWindow % 2 == 0:
        raise ValueError("smoothWindow must be an odd number.")

    # Get the result to smooth
    smoothRslt = results[:, comp]

    # Create a mask for all the non-nan values - will use later on to make the interpolated
    # values NaN again
    mask = ~np.isnan(smoothRslt)

    # Drop all NaN values and fill with nearest neighbor interpolation - only do this when
    # there are NaN values
    smoothRslt = _fillMissingData_(
        results[:, CompID.XCoordID], results[:, CompID.YCoordID], smoothRslt
    )

    # Apply Savitzky-Golay smoothing and reset the NaN values to indicate points not found
    if derivative == "none":
        smoothRslt = sgolay2d(
            smoothRslt.reshape(nCols, nRows), smoothWindow, smoothOrder
        )
        smoothRslt[~mask.reshape(nCols, nRows)] = np.nan
        smoothRslt = smoothRslt.reshape(-1, order="C")

        return smoothRslt

    # If we asked for the derivatives
    elif derivative == "both":
        drdc, drdr = sgolay2d(
            smoothRslt.reshape(nCols, nRows),
            smoothWindow,
            smoothOrder,
            derivative="both",
        )
        drdc[~mask.reshape(nCols, nRows)] = np.nan
        drdr[~mask.reshape(nCols, nRows)] = np.nan
        drdc = drdc.reshape(-1, order="C") / float(stepSize)
        drdr = drdr.reshape(-1, order="C") / float(stepSize)

        # Correct for subset step size

        return drdc, drdr

    # Else throw an exception
    else:
        raise ValueError(
            "Invalid derivative argument - only none or both are supported."
        )


# --------------------------------------------------------------------------------------------
def _fillMissingData_(dataX, dataY, dataVal):
    """
    Fill missing data values (specificall NaN's) using linear interpolation.

    Parameters:
      - dataX (numpy.ndarray): Array of x-coordinates.
      - dataY (numpy.ndarray): Array of y-coordinates.
      - dataVal (numpy.ndarray): Array of data values.

    Returns:
      - numpy.ndarray: Array of data values with missing values filled using
        linear interpolation.
    """

    # Check if there are NaN values to interpolate
    if np.isnan(dataVal).any():
        try:
            # Get a mask for the values that are not NaN
            mask = ~np.isnan(dataVal)

            # Setup the nearest neighbor interpolator
            # interp = LinearNDInterpolator(
            interp = NearestNDInterpolator(
                list(zip(dataX[mask], dataY[mask])), dataVal[mask]
            )

            # Interpoloate all nan values
            dataVal[~mask] = interp(dataX[~mask], dataY[~mask])

        except Exception as e:
            newMsg = (
                "Not enough matched subsets for smoothing.  For displacement data, "
            )
            newMsg += "smoothing can be turned off by setting smoothWindow=0.  For strain data, "
            newMsg += (
                "smoothing is required.  Try increasing the subset size or decreasing "
            )
            newMsg += "the step size."

            raise ValueError(newMsg) from e

    return dataVal


# --------------------------------------------------------------------------------------------
def _createCutLineGraph_(
    nCols, nRows, dataX, dataY, dataZ, cutValues, cutComp, ylabel, interpolate
):
    """
    Create a cut line graph based on the given data.  Used for both displacement and
    strain plots

    Parameters:
        - nCols (int): The number of columns in the data.
        - nRows (int): The number of rows in the data.
        - dataX (ndarray): The X-coordinate data.
        - dataY (ndarray): The Y-coordinate data.
        - dataZ (ndarray): The values data.
        - cutValues (list): The values at which to make the cut lines.
        - cutComp (Comp): The component along which to make the cut lines (X or Y).
        - ylabel (str): The label for the Y-axis.
        - interpolate (bool): Whether to interpolate the data or use nearest values.

    Returns:
        - fig: The matplotlib plot object.
        - ax: The matplotlib axis object.

    Raises:
        None

    """

    if cutValues is None:
        cutValues = [0]

    # Process the raw data arrays
    X = dataX.reshape(nCols, nRows)
    X = X.mean(axis=1)
    Y = dataY.reshape(nCols, nRows)
    Y = Y.mean(axis=0)

    # Setup the line styles and colours
    fig, ax = plt.subplots()
    colormap = plt.cm.hsv
    lsmap = ["-", ":", "--", "-."]
    ax.set_prop_cycle(
        color=[colormap(i) for i in np.linspace(0, 1, len(cutValues))],
        ls=np.resize(lsmap, len(cutValues)),
    )

    # Setup the data to plot - first the interpolation case
    if interpolate:
        # Fill missing data and setup the interpolator
        Z = _fillMissingData_(dataX, dataY, dataZ)
        Z = Z.reshape(nCols, nRows)
        rbs = RectBivariateSpline(X, Y, Z, kx=3, ky=3)

        # Setup the x and y data and create the plot depending on the cutComp
        if cutComp == CompID.XCoordID:
            # Setup the data
            xlabel = "y (pixels)"
            x = np.linspace(np.min(Y), np.max(Y), 101)
            y = np.dot(
                np.ones((x.shape[0], 1)), np.array(cutValues).reshape(1, len(cutValues))
            )

            # Make the plots based on the interpolation
            for col in range(y.shape[1]):
                z = rbs.ev(y[:, col], x)
                label = f"x={cutValues[col]:d} px"
                ax.plot(x, z, label=label)

        elif cutComp == CompID.YCoordID:
            # Setup the data
            xlabel = "x (pixels)"
            x = np.linspace(np.min(X), np.max(X), 101)
            y = np.dot(
                np.ones((x.shape[0], 1)), np.array(cutValues).reshape(1, len(cutValues))
            )

            # Make the plots based on the interpolation
            for col in range(y.shape[1]):
                z = rbs.ev(x, y[:, col])
                label = f"y={cutValues[col]:d} px"
                ax.plot(x, z, label=label)

        # Add the legend and the x, y labels
        ax.legend()
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    # No interpolation - get nearest values
    else:
        # Reshape the value data
        Z = dataZ.reshape(nCols, nRows)

        # Get nearest neighbor indices for cutlines
        indices = np.zeros_like(cutValues)
        if cutComp == CompID.XCoordID:
            # Setup the data
            xlabel = "y (pixels)"
            for idx, val in enumerate(cutValues):
                indices[idx] = np.abs(X - val).argmin()
            x = Y
            y = Z[indices, :]
            for i in range(len(cutValues)):
                label = f"x={int(X[indices[i]]):d} px"
                ax.plot(x, y[i, :], label=label)
            ax.legend()

        elif cutComp == CompID.YCoordID:
            # Setup the data
            xlabel = "x (pixels)"
            for idx, val in enumerate(cutValues):
                indices[idx] = np.abs(Y - val).argmin()
            x = X
            y = Z[:, indices]
            for i in range(len(cutValues)):
                label = f"y={int(Y[indices[i]]):d} px"
                ax.plot(x, y[:, i], label=label)
            ax.legend()

        # Display the x and y labels
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    return fig, ax


# --------------------------------------------------------------------------------------------
def getDispTimeHistory(
    resultsFile,
    points,
    dispComp=DispComp.DISP_MAG,
    smoothWindow=0,
    smoothOrder=2,
    interpolate=False,
):
    """
    Calculate and return displacement time history data at one or more points for all
    image pairs in the results file.

    Parameters:
        - resultsFile (string): Results file from sundic.
        - points (list): List of (x, y) tuples in pixel coordinates.
        - dispComp (Comp, optional): Component of the displacement to return.
            Default is DispComp.DISP_MAG.
        - smoothWindow (int, optional): Size of the window used for Savitzky-Golay
          smoothing. Must be an odd number and a value of 0 indicates no smoothing.
          Default is 0.
        - smoothOrder (int, optional): Order of the Savitzky-Golay smoothing polynomial.
          Default is 2.
        - interpolate (bool, optional): Flag to interpolate displacement values at the
          specified points. Default is False, in which case nearest subset values are used.

    Returns:
        - imgPairs (ndarray): Image pair indices, shape (nPairs,).
        - dispHist (ndarray): Displacement history values, shape (nPoints, nPairs).
        - usedPoints (list): List of (x, y) points actually used to sample data.
          If interpolate=False, these are nearest subset coordinates.
          If interpolate=True, these are the requested input points.

    Raises:
        - ValueError: If an invalid dispComp argument is provided.
        - ValueError: If points is empty or not in the expected format.
    """

    # Validate displacement component
    if dispComp not in (DispComp.X_DISP, DispComp.Y_DISP, DispComp.DISP_MAG):
        raise ValueError("Invalid dispComp argument - use the Comp object.")

    # Validate points
    if not points or not isinstance(points, (list, tuple)):
        raise ValueError("Points must be a non-empty list of (x, y) tuples.")
    for p in points:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError("Each point must be an (x, y) tuple.")

    # Open results file and get number of image pairs from the first subset dimension
    inFile = dataFile.DataFile.openReader(resultsFile)
    nPairs = inFile.getNumImagePairs()
    inFile.close()

    imgPairs = np.arange(nPairs)

    # Initialize output
    nPoints = len(points)
    dispHist = np.full((nPoints, nPairs), np.nan, dtype=float)

    # Will hold nearest subset points when interpolate=False
    usedPoints = [(float(p[0]), float(p[1])) for p in points]

    # Loop over all image pairs and sample requested component at requested points
    for pairIdx in imgPairs:
        results, _, _ = getDisplacements(
            resultsFile,
            int(pairIdx),
            dilation=0,
            smoothWindow=smoothWindow,
            smoothOrder=smoothOrder,
        )

        dataX = results[:, CompID.XCoordID]
        dataY = results[:, CompID.YCoordID]
        dataZ = results[:, dispComp.value]

        if interpolate:
            # Interpolate requested component values onto the requested points
            validMask = ~np.isnan(dataZ)
            if np.any(validMask):
                interp = NearestNDInterpolator(
                    list(zip(dataX[validMask], dataY[validMask])), dataZ[validMask]
                )
                for i, (px, py) in enumerate(points):
                    dispHist[i, pairIdx] = float(interp(px, py))
            # usedPoints remain the requested points
        else:
            # Use nearest subset-point values
            for i, (px, py) in enumerate(points):
                d2 = (dataX - px) ** 2 + (dataY - py) ** 2
                idx = int(np.argmin(d2))
                dispHist[i, pairIdx] = dataZ[idx]

                # Store nearest point coordinates once (for first pair only)
                if pairIdx == 0:
                    usedPoints[i] = (float(dataX[idx]), float(dataY[idx]))

    return imgPairs, dispHist, usedPoints


# --------------------------------------------------------------------------------------------
def plotDispTimeHistory(
    resultsFile,
    points,
    dispComp=DispComp.DISP_MAG,
    gridLines=True,
    showPlot=True,
    fileName="",
    smoothWindow=0,
    smoothOrder=2,
    interpolate=False,
    return_fig=False,
):
    """
    Plot displacement time history for one or more points. The x-axis is image pair index
    and the y-axis is the requested displacement component.

    Parameters:
        - resultsFile (string): Results file from sundic.
        - points (list): List of (x, y) tuples in pixel coordinates.
        - dispComp (Comp, optional): Component of the displacement to plot.
            Default is DispComp.DISP_MAG.
        - gridLines (bool, optional): Flag to plot grid lines. Default is True.
        - showPlot (bool, optional): Flag to show the plot. Default is True.
        - fileName (str, optional): Name of the file to save the plot. Default is ''.
        - smoothWindow (int, optional): Size of the window used for Savitzky-Golay
          smoothing. Must be an odd number and a value of 0 indicates no smoothing.
          Default is 0.
        - smoothOrder (int, optional): Order of the Savitzky-Golay smoothing polynomial.
          Default is 2.
        - interpolate (bool, optional): Flag to interpolate values at the specified points.
          Default is False, in which case nearest subset values are used.
        - return_fig (bool, optional): Flag to return the figure object. Default is False.

    Returns:
        - fig: The matplotlib plot object.
    """

    # Get time history data
    imgPairs, dispHist, usedPoints = getDispTimeHistory(
        resultsFile,
        points,
        dispComp=dispComp,
        smoothWindow=smoothWindow,
        smoothOrder=smoothOrder,
        interpolate=interpolate,
    )

    # Setup y label
    if dispComp == DispComp.DISP_MAG:
        ylabel = "Displacement Magnitude (pixels)"
    elif dispComp == DispComp.X_DISP:
        ylabel = "Displacement X (pixels)"
    elif dispComp == DispComp.Y_DISP:
        ylabel = "Displacement Y (pixels)"
    else:
        raise ValueError("Invalid dispComp argument - use the Comp object.")

    # Create figure
    fig, ax = plt.subplots()

    # Plot each point history
    for i, p in enumerate(usedPoints):
        label = f"x={p[0]:.1f}, y={p[1]:.1f}"
        ax.plot(imgPairs, dispHist[i, :], label=label)

    ax.set_xlabel("Image pair index")
    ax.set_ylabel(ylabel)
    ax.legend()

    # Show gridlines if requested
    if gridLines:
        ax.grid()

    # Show and or save the plot
    if showPlot:
        plt.show()
    if fileName:
        plt.savefig(fileName)

    if return_fig:
        return fig


# --------------------------------------------------------------------------------------------
def getStrainTimeHistory(
    resultsFile,
    points,
    strainComp=StrainComp.VM_STRAIN,
    smoothWindow=9,
    smoothOrder=2,
    interpolate=False,
):
    """
    Calculate and return strain time history data at one or more points for all
    image pairs in the results file.

    Parameters:
        - resultsFile (string): Results file from sundic.
        - points (list): List of (x, y) tuples in pixel coordinates.
        - strainComp (Comp, optional): Component of the strain to return.
            Default is StrainComp.VM_STRAIN.
        - smoothWindow (int, optional): Size of the window used for Savitzky-Golay
          smoothing. Must be an odd number larger than 0. Default is 9.
        - smoothOrder (int, optional): Order of the Savitzky-Golay smoothing polynomial.
          Default is 2.
        - interpolate (bool, optional): Flag to interpolate strain values at the
          specified points. Default is False, in which case nearest subset values are used.

    Returns:
        - imgPairs (ndarray): Image pair indices, shape (nPairs,).
        - strainHist (ndarray): Strain history values, shape (nPoints, nPairs).
        - usedPoints (list): List of (x, y) points actually used to sample data.
          If interpolate=False, these are nearest subset coordinates.
          If interpolate=True, these are the requested input points.

    Raises:
        - ValueError: If an invalid strainComp argument is provided.
        - ValueError: If points is empty or not in the expected format.
    """

    # Validate strain component
    if strainComp not in (
        StrainComp.X_STRAIN,
        StrainComp.Y_STRAIN,
        StrainComp.SHEAR_STRAIN,
        StrainComp.VM_STRAIN,
    ):
        raise ValueError("Invalid strainComp argument - use the Comp object.")

    # Validate points
    if not points or not isinstance(points, (list, tuple)):
        raise ValueError("points must be a non-empty list of (x, y) tuples.")
    for p in points:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError("Each point must be an (x, y) tuple.")

    # Open results file and get number of image pairs from the first subset dimension
    inFile = dataFile.DataFile.openReader(resultsFile)
    nPairs = inFile.getNumImagePairs()
    inFile.close()

    imgPairs = np.arange(nPairs)

    # Initialize output
    nPoints = len(points)
    strainHist = np.full((nPoints, nPairs), np.nan, dtype=float)

    # Will hold nearest subset points when interpolate=False
    usedPoints = [(float(p[0]), float(p[1])) for p in points]

    # Loop over all image pairs and sample requested component at requested points
    for pairIdx in imgPairs:
        results, _, _ = getStrains(
            resultsFile,
            int(pairIdx),
            dilation=0,
            smoothWindow=smoothWindow,
            smoothOrder=smoothOrder,
        )

        dataX = results[:, CompID.XCoordID]
        dataY = results[:, CompID.YCoordID]
        dataZ = results[:, strainComp.value]

        if interpolate:
            # Interpolate requested component values onto the requested points
            validMask = ~np.isnan(dataZ)
            if np.any(validMask):
                interp = NearestNDInterpolator(
                    list(zip(dataX[validMask], dataY[validMask])), dataZ[validMask]
                )
                for i, (px, py) in enumerate(points):
                    strainHist[i, pairIdx] = float(interp(px, py))
            # usedPoints remain the requested points
        else:
            # Use nearest subset-point values
            for i, (px, py) in enumerate(points):
                d2 = (dataX - px) ** 2 + (dataY - py) ** 2
                idx = int(np.argmin(d2))
                strainHist[i, pairIdx] = dataZ[idx]

                # Store nearest point coordinates once (for first pair only)
                if pairIdx == 0:
                    usedPoints[i] = (float(dataX[idx]), float(dataY[idx]))

    return imgPairs, strainHist, usedPoints


# --------------------------------------------------------------------------------------------
def plotStrainTimeHistory(
    resultsFile,
    points,
    strainComp=StrainComp.VM_STRAIN,
    gridLines=True,
    showPlot=True,
    fileName="",
    smoothWindow=9,
    smoothOrder=2,
    interpolate=False,
    return_fig=False,
):
    """
    Plot strain time history for one or more points. The x-axis is image pair index
    and the y-axis is the requested strain component.

    Parameters:
        - resultsFile (string): Results file from sundic.
        - points (list): List of (x, y) tuples in pixel coordinates.
        - strainComp (Comp, optional): Component of the strain to plot.
            Default is StrainComp.VM_STRAIN.
        - gridLines (bool, optional): Flag to plot grid lines. Default is True.
        - showPlot (bool, optional): Flag to show the plot. Default is True.
        - fileName (str, optional): Name of the file to save the plot. Default is ''.
        - smoothWindow (int, optional): Size of the window used for Savitzky-Golay
          smoothing. Must be an odd number larger than 0. Default is 9.
        - smoothOrder (int, optional): Order of the Savitzky-Golay smoothing polynomial.
          Default is 2.
        - interpolate (bool, optional): Flag to interpolate values at the specified points.
          Default is False, in which case nearest subset values are used.
        - return_fig (bool, optional): Flag to return the figure object. Default is False.

    Returns:
        - fig: The matplotlib plot object.
    """

    # Get time history data
    imgPairs, strainHist, usedPoints = getStrainTimeHistory(
        resultsFile,
        points,
        strainComp=strainComp,
        smoothWindow=smoothWindow,
        smoothOrder=smoothOrder,
        interpolate=interpolate,
    )

    # Setup y label
    if strainComp == StrainComp.SHEAR_STRAIN:
        ylabel = "Strain (XY component)"
    elif strainComp == StrainComp.X_STRAIN:
        ylabel = "Strain (X component)"
    elif strainComp == StrainComp.Y_STRAIN:
        ylabel = "Strain (Y component)"
    elif strainComp == StrainComp.VM_STRAIN:
        ylabel = "Strain (Von Mises)"
    else:
        raise ValueError("Invalid strainComp argument - use the Comp object.")

    # Create figure
    fig, ax = plt.subplots()

    # Plot each point history
    for i, p in enumerate(usedPoints):
        label = f"x={p[0]:.1f}, y={p[1]:.1f}"
        ax.plot(imgPairs, strainHist[i, :], label=label)

    ax.set_xlabel("Image pair index")
    ax.set_ylabel(ylabel)
    ax.legend()

    # Show gridlines if requested
    if gridLines:
        ax.grid()

    # Show and or save the plot
    if showPlot:
        plt.show()
    if fileName:
        plt.savefig(fileName)

    if return_fig:
        return fig
