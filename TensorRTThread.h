#ifndef TENSORRTTHREAD_H
#define TENSORRTTHREAD_H

#include <QThread>
#include <QMutex>
#include <QWaitCondition>
#include <QDebug>
#include <opencv2/opencv.hpp>
#include <memory>
#include <vector>
#include <queue>
#include <atomic>

// TensorRT includes
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <curand.h>
#include <cudnn.h>

#include "struct.h"
// #include "ObjectTracker.h" // 移除，目标跟踪在DisplayThread中处理

using namespace cv;
using namespace nvinfer1;

// CUDA错误检查宏
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            qDebug() << "CUDA error at" << __FILE__ << ":" << __LINE__ << "-" << cudaGetErrorString(error); \
            throw std::runtime_error("CUDA error: " + std::string(cudaGetErrorString(error))); \
        } \
    } while(0)

// TensorRT日志记录器
class Logger : public ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            qDebug() << "TensorRT:" << msg;
        }
    }
};

// TensorRT推理线程类
class TensorRTThread : public QThread {
    Q_OBJECT

public:
    explicit TensorRTThread(InputQueue* inputQueue, 
                           ResultQueue* resultQueue,
                           float* confidence,
                           uint32_t lastcount,
                           int camera_id,
                           const QString& enginePath,
                           QObject* parent = nullptr);
    
    ~TensorRTThread();
    
    // 控制方法
    void stopThread();
    void pauseThread();
    void resumeThread();
    
    // 设置参数
    void setConfidenceThreshold(float threshold) { m_confidenceThreshold = threshold; }
    void setNMSThreshold(float threshold) { m_nmsThreshold = threshold; }
    void setInputSize(const cv::Size& size) { m_inputSize = size; }
    
protected:
    void run() override;
    
private:
    // 初始化和清理
    bool initializeTensorRT();
    bool loadEngine(const QString& enginePath);
    bool allocateBuffers();
    void cleanup();
    
    // 推理相关
    bool preprocessImage(const cv::Mat& image, float* inputBuffer);
    std::vector<Detection> postprocessOutput(float* outputBuffer, const cv::Mat& originalImage);
    std::vector<Detection> performNMS(const std::vector<Detection>& detections);
    
    // 工具函数
    cv::Mat drawDetections(const cv::Mat& image, const std::vector<Detection>& detections);
    float calculateRotatedIoU(const Detection& det1, const Detection& det2);
    
private:
    // 线程控制
    std::atomic<bool> m_running{false};
    std::atomic<bool> m_paused{false};
    QMutex m_pauseMutex;
    QWaitCondition m_pauseCondition;
    
    // 队列和参数
    InputQueue* m_inputQueue;
    ResultQueue* m_resultQueue;
    float* m_confidence;
    uint32_t m_lastCount;
    int m_cameraId;
    
    // TensorRT相关
    Logger m_logger;
    std::unique_ptr<IRuntime> m_runtime;
    std::unique_ptr<ICudaEngine> m_engine;
    std::unique_ptr<IExecutionContext> m_context;
    
    // CUDA相关
    cudaStream_t m_cudaStream;
    void* m_deviceInputBuffer;
    void* m_deviceOutputBuffer;
    float* m_hostInputBuffer;
    float* m_hostOutputBuffer;
    
    // 模型参数
    cv::Size m_inputSize{640, 640};
    float m_confidenceThreshold{0.55f};
    float m_nmsThreshold{0.35f};
    
    // 缓冲区大小
    size_t m_inputBufferSize;
    size_t m_outputBufferSize;
    
    // 输入输出信息
    int m_inputIndex;
    int m_outputIndex;
    std::vector<int64_t> m_inputDims;
    std::vector<int64_t> m_outputDims;
    
    // 对象跟踪器已移除，在DisplayThread中处理
    
    // Letterbox预处理信息
    std::vector<int> m_padInfo;  // [resized_h, resized_w, pad_y, pad_x]
    
    // 性能统计
    std::chrono::high_resolution_clock::time_point m_lastFrameTime;
    double m_avgInferenceTime{0.0};
    int m_frameCount{0};
};

#endif // TENSORRTTHREAD_H