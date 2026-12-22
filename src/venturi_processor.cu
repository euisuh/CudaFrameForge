#include "venturi_processor.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

// Keep the input policy aligned with utils/venturi.py.
constexpr auto captureOptions = "format_whitelist;mov,avi|protocol_whitelist;file|enable_drefs;0";
constexpr auto maxBytes = 1024ULL * 1024 * 1024;
constexpr auto maxSide = 4096;
constexpr auto maxFramePixels = 4096 * 2160;
constexpr auto maxFrames = 18000;
constexpr auto maxTotalPixels = 10000000000ULL;

void checkDimensions(double width, double height) {
    if (!(width > 0 && height > 0 && width <= maxSide && height <= maxSide &&
          width * height <= maxFramePixels)) {
        throw std::runtime_error("Video exceeds the frame dimensions limit or has invalid dimensions.");
    }
    if (std::fmod(width, 2) != 0 || std::fmod(height, 2) != 0) {
        throw std::runtime_error("Video width and height must be even for MP4 encoding.");
    }
}

NppStreamContext defaultStreamContext() {
    NppStreamContext context{};
    cudaDeviceProp device{};
    CUDA_CHECK(cudaGetDevice(&context.nCudaDeviceId));
    CUDA_CHECK(cudaGetDeviceProperties(&device, context.nCudaDeviceId));
    context.nMultiProcessorCount = device.multiProcessorCount;
    context.nMaxThreadsPerMultiProcessor = device.maxThreadsPerMultiProcessor;
    context.nMaxThreadsPerBlock = device.maxThreadsPerBlock;
    context.nSharedMemPerBlock = device.sharedMemPerBlock;
    context.nCudaDevAttrComputeCapabilityMajor = device.major;
    context.nCudaDevAttrComputeCapabilityMinor = device.minor;
    context.nStreamFlags = cudaStreamDefault;
    return context;
}

struct TemporaryOutput {
    fs::path directory;
    fs::path video;

    explicit TemporaryOutput(const fs::path& destination) {
        auto pattern = (destination.parent_path() / ".venturi-XXXXXX").string();
        if (!mkdtemp(pattern.data())) {
            throw std::runtime_error("Unable to create a temporary output directory.");
        }
        directory = pattern;
        video = directory / "output.mp4";
    }

    ~TemporaryOutput() {
        std::error_code ignored;
        fs::remove(video, ignored);
        fs::remove(directory, ignored);
    }
};

struct InputFile {
    const int fd;

    explicit InputFile(const fs::path& path) : fd(open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC)) {
        if (fd < 0) {
            throw std::runtime_error("Unable to open the input file.");
        }
    }

    InputFile(const InputFile&) = delete;
    InputFile& operator=(const InputFile&) = delete;
    ~InputFile() { close(fd); }
};

void enhanceVideoFrame(const cv::Mat& frame, DeviceBuffer& input, DeviceBuffer& output,
                       const NppStreamContext& context, cv::VideoWriter& writer) {
    const size_t rowBytes = frame.cols * sizeof(Npp32f);
    const NppiSize roi{frame.cols, frame.rows};
    cv::Mat green, pixels;
    cv::extractChannel(frame, green, 1);
    green.convertTo(pixels, CV_32F);
    CUDA_CHECK(cudaMemcpy2D(input.ptr, input.pitch, pixels.ptr(), pixels.step,
                            rowBytes, frame.rows, cudaMemcpyHostToDevice));
    NPP_CHECK(nppiFilterScharrHorizBorder_32f_C1R_Ctx(
        input.ptr, input.pitch, roi, {0, 0}, output.ptr, output.pitch, roi,
        NPP_BORDER_REPLICATE, context));
    CUDA_CHECK(cudaMemcpy2D(pixels.ptr(), pixels.step, output.ptr, output.pitch,
                            rowBytes, frame.rows, cudaMemcpyDeviceToHost));

    cv::Mat edges;
    cv::convertScaleAbs(pixels, edges);
    writer.write(edges);
}

void rejectSameFile(const struct stat& source, const fs::path& destination) {
    struct stat target{};
    if (stat(destination.c_str(), &target) == 0 &&
        source.st_dev == target.st_dev && source.st_ino == target.st_ino) {
        throw std::runtime_error("Input and output must be different files.");
    }
}

void processVideo(const fs::path& source, const fs::path& destination) {
    if (destination.extension() != ".mp4") {
        throw std::runtime_error("Output path must end in .mp4.");
    }
    const InputFile localSource(source);
    struct stat sourceMetadata{};
    if (fstat(localSource.fd, &sourceMetadata) != 0 || !S_ISREG(sourceMetadata.st_mode)) {
        throw std::runtime_error("Input must be a regular local file.");
    }
    if (static_cast<unsigned long long>(sourceMetadata.st_size) > maxBytes) {
        throw std::runtime_error("Video exceeds the file size limit.");
    }
    rejectSameFile(sourceMetadata, destination);
    if (cv::getVersionMajor() == 4 && cv::getVersionMinor() == 11) {
        throw std::runtime_error("OpenCV 4.11 ignores FFmpeg capture options. Use OpenCV 4.12 or newer.");
    }
    if (setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", captureOptions, 1) != 0) {
        throw std::runtime_error("Unable to configure FFmpeg input restrictions.");
    }
    cv::VideoCapture capture("/proc/self/fd/" + std::to_string(localSource.fd), cv::CAP_FFMPEG,
                             {cv::CAP_PROP_OPEN_TIMEOUT_MSEC, 10000,
                              cv::CAP_PROP_READ_TIMEOUT_MSEC, 10000});
    if (!capture.isOpened()) {
        throw std::runtime_error("Failed to open the source video file.");
    }

    const double fps = capture.get(cv::CAP_PROP_FPS);
    const double width = capture.get(cv::CAP_PROP_FRAME_WIDTH);
    const double height = capture.get(cv::CAP_PROP_FRAME_HEIGHT);
    checkDimensions(width, height);
    const double declared = capture.get(cv::CAP_PROP_FRAME_COUNT);
    if (declared > maxFrames || declared * width * height > maxTotalPixels) {
        throw std::runtime_error("Video exceeds the processing limit.");
    }
    cv::Mat frame;
    if (!std::isfinite(fps) || fps <= 0 || !capture.read(frame)) {
        throw std::runtime_error("Source must have a valid frame rate and decodable frames.");
    }
    const cv::Size size = frame.size();
    checkDimensions(size.width, size.height);
    TemporaryOutput temporary(destination);
    cv::VideoWriter writer(temporary.video.string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                           fps, size, false);
    if (!writer.isOpened()) {
        throw std::runtime_error("Unable to open the output video writer.");
    }

    const auto context = defaultStreamContext();
    const size_t rowBytes = size.width * sizeof(Npp32f);
    DeviceBuffer input(rowBytes, size.height), output(rowBytes, size.height);
    size_t written = 0;
    do {
        if (frame.size() != size) {
            throw std::runtime_error("Source frame dimensions changed.");
        }
        if (++written > maxFrames || written * size.width * size.height > maxTotalPixels) {
            throw std::runtime_error("Video exceeds the processing limit.");
        }
        enhanceVideoFrame(frame, input, output, context, writer);
    } while (capture.read(frame));
    if (written < declared && std::isfinite(declared) && std::floor(declared) == declared) {
        throw std::runtime_error("Video ended early: decoded " + std::to_string(written) +
                                 " of " + std::to_string(static_cast<size_t>(declared)) + " frames.");
    }
    writer.release();
    capture.release();

    cv::VideoCapture encoded(temporary.video.string(), cv::CAP_FFMPEG);
    const double encodedFps = encoded.get(cv::CAP_PROP_FPS);
    if (!encoded.isOpened() || !std::isfinite(encodedFps) || std::abs(encodedFps - fps) > 0.01) {
        throw std::runtime_error("Output video is unreadable or has an unexpected frame rate.");
    }
    size_t decoded = 0;
    while (encoded.read(frame)) {
        if (frame.size() != size) {
            throw std::runtime_error("Output video dimensions changed.");
        }
        if (++decoded > written) {
            throw std::runtime_error("Output video frame count differs from the input.");
        }
    }
    if (decoded != written) {
        throw std::runtime_error("Output video frame count differs from the input.");
    }
    encoded.release();
    if (chmod(temporary.video.c_str(), S_IRUSR | S_IWUSR) != 0) {
        throw std::runtime_error("Unable to set private output permissions.");
    }
    rejectSameFile(sourceMetadata, destination);
    fs::rename(temporary.video, destination);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " INPUT_VIDEO OUTPUT_VIDEO\n";
        return EXIT_FAILURE;
    }
    try {
        processVideo(argv[1], argv[2]);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
