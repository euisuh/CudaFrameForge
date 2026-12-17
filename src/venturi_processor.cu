#include "venturi_processor.h"

void enhanceVideoFrame(cv::Mat &inputMat, cv::VideoWriter &videoStream) {
    int matType = inputMat.type();
    int matStep = inputMat.step;
    inputMat.convertTo(inputMat, CV_32FC3);
    DeviceBuffer gpuInputMat, gpuProcessedResult, gpuGreenFilterOutput;
    size_t stride;

    // Memory allocation on GPU and transfer of input matrix
    CUDA_CHECK(cudaMallocPitch(&gpuInputMat.ptr, &stride, 3 * inputMat.cols * sizeof(Npp32f), inputMat.rows));
    CUDA_CHECK(cudaMemcpy2D(gpuInputMat.ptr, stride, inputMat.ptr(), inputMat.step, 3 * inputMat.cols * sizeof(Npp32f), inputMat.rows, cudaMemcpyHostToDevice));

    // Set up buffers for channel separation
    size_t filterStride;
    CUDA_CHECK(cudaMallocPitch(&gpuProcessedResult.ptr, &filterStride, inputMat.cols * sizeof(Npp32f), inputMat.rows));
    CUDA_CHECK(cudaMallocPitch(&gpuGreenFilterOutput.ptr, &filterStride, inputMat.cols * sizeof(Npp32f), inputMat.rows));

    NppiSize roi;
    roi.width = inputMat.cols;
    roi.height = inputMat.rows;

    // Channel isolation (green)
    NPP_CHECK(nppiCopy_32f_C3C1R(gpuInputMat.ptr + 1, stride, gpuGreenFilterOutput.ptr, filterStride, roi));

    // Apply Scharr horizontal filter for edge detection
    NPP_CHECK(nppiFilterScharrHoriz_32f_C1R(gpuGreenFilterOutput.ptr, filterStride, gpuProcessedResult.ptr, filterStride, roi));

    // Prepare the matrix for final output
    cv::Mat channelMat(inputMat.rows, inputMat.cols, CV_32FC1);
    cv::Mat grayMat(inputMat.rows, inputMat.cols, matType);

    CUDA_CHECK(cudaMemcpy2D(channelMat.ptr(), channelMat.step, gpuProcessedResult.ptr, filterStride, inputMat.cols * sizeof(Npp32f), inputMat.rows, cudaMemcpyDeviceToHost));
    channelMat.convertTo(channelMat, CV_8UC1);
    cv::cvtColor(channelMat, grayMat, cv::COLOR_GRAY2BGR);

    // Output the frame into the video stream
    videoStream.write(grayMat);

    // Release GPU resources
    gpuInputMat.release();
    gpuProcessedResult.release();
    gpuGreenFilterOutput.release();
}

__host__ int main(int argc, char** argv) {
    std::cout << "Initializing Video Processing by Venturi Systems\n";

    if (argc != 3) {
        std::cerr << "Error: Expected two arguments, received " << argc - 1 << ". Please provide a source and destination video path.\n";
        return EXIT_FAILURE;
    }

    cv::VideoCapture captureDevice(argv[1]);
    if (!captureDevice.isOpened()) {
        std::cerr << "Failed to open the source video file.\n";
        return EXIT_FAILURE;
    }

    int captureWidth = static_cast<int>(captureDevice.get(cv::CAP_PROP_FRAME_WIDTH));
    int captureHeight = static_cast<int>(captureDevice.get(cv::CAP_PROP_FRAME_HEIGHT));
    double frameRate = captureDevice.get(cv::CAP_PROP_FPS);

    cv::VideoWriter outputStream(argv[2], cv::VideoWriter::fourcc('M', 'P', '4', 'V'), frameRate, cv::Size(captureWidth, captureHeight));
    if (!outputStream.isOpened()) {
        std::cerr << "Unable to create the output video file with the specified codec.\n";
        return EXIT_FAILURE;
    }

    cv::Mat frameBuffer;
    int frameCount = 0;
    while (captureDevice.read(frameBuffer)) {
        std::cout << "Enhancing Frame: " << frameCount << "\n";
        frameCount++;

        try {
            enhanceVideoFrame(frameBuffer, outputStream);
        } catch (const std::exception& e) {
            std::cerr << e.what() << "\n";
            return EXIT_FAILURE;
        }
    }

    return EXIT_SUCCESS;
}
