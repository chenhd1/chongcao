#pragma once

#include <QThread>
#include <QMutex>
#include <QQueue>
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include <memory>
#include <onnxruntime_cxx_api.h> // 直接包含ONNX Runtime头文件
#include "cuda_config.h"  // 包含CUDA配置
#ifdef USE_CUDA
#include <cuda_runtime.h>
#include <onnxruntime_c_api.h>
#endif
#include "struct.h"

float calculateRotatedIoU(const Detection& det1, const Detection& det2);
float calculateIoU(const Detection& det1, const Detection& det2);
// 旋转框的NMS实现
std::vector<Detection> rotatedNMS(const std::vector<Detection>& detections, float nms_threshold);


class RunThread : public QThread {
    Q_OBJECT

public:
    RunThread(InputQueue* inputQueue, ResultQueue* resultQueue,
        float* confidence, uint32_t lastCount, int camera_id, QObject* parent = nullptr);
    ~RunThread() override;
    void stop();
    void pause();
    void resume();
    std::vector<Detection> getDetections() const;
    cv::Mat getResultImage() const { return m_resultImage; }

    uint32_t total_cnt = 0;
    uint32_t targetcount = 1;

signals:
    void detectionCompleted(uint32_t cnt);
    void CountSuccess(int pos);

protected:
    void run() override;

private:
    ResultQueue* resultQueue;
    int camera_id;
    float* m_confidence;
    uint32_t m_lastCount;
    
    // 预分配的预处理图像缓冲区
    cv::Mat m_preprocessedImage;
    
    // CUDA异步流和内存池
#ifdef USE_CUDA
    cudaStream_t m_cudaStream;
    void* m_deviceInputBuffer;
    void* m_deviceOutputBuffer;
    size_t m_inputBufferSize;
    size_t m_outputBufferSize;
    bool m_cudaInitialized;
#endif
    
    // 内存池管理
    std::vector<std::unique_ptr<float[]>> m_inputMemoryPool;
    std::vector<std::unique_ptr<float[]>> m_outputMemoryPool;
    size_t m_poolIndex;
    // 初始化模型输入信息
    void initializeModelInfo(Ort::Session& session, Ort::AllocatorWithDefaultOptions& allocator,
                           std::vector<const char*>& input_names, 
                           std::vector<Ort::AllocatedStringPtr>& input_names_ptr,
                           std::vector<std::vector<int64_t>>& input_shapes,
                           bool& isDynamicInputShape);

    cv::Mat preprocess_img(cv::Mat& img, int input_w, int input_h, std::vector<int>& padsize);
    
    // 初始化模型输出信息
    void initializeOutputInfo(Ort::Session& session, Ort::AllocatorWithDefaultOptions& allocator,
                            std::vector<const char*>& output_names, 
                            std::vector<Ort::AllocatedStringPtr>& output_names_ptr,
                            std::vector<std::vector<int64_t>>& output_shapes,
                            int& classNums, bool& hasMask);
    
    // 处理单张图片
    void processImage(const cv::Mat& image, Ort::Session& session, 
                      Ort::MemoryInfo& memory_info,
                      const std::vector<const char*>& input_names,
                      const std::vector<const char*>& output_names,
                      const std::vector<int64_t>& input_dims,
                      const std::vector<std::vector<int64_t>>& output_shapes,
                      bool hasMask);
    
    // CUDA和内存池相关方法
#ifdef USE_CUDA
    bool initializeCuda();
    void cleanupCuda();
    bool allocateDeviceMemory(size_t inputSize, size_t outputSize);
#endif
    void initializeMemoryPool(size_t inputSize, size_t outputSize);
    float* getInputBuffer();
    float* getOutputBuffer();
    void releaseBuffer(float* buffer);
    
private:
    QMutex m_mutex;
    InputQueue* inputQueue;
    bool m_stop;
    bool m_paused;
    QQueue<cv::Mat> m_imageQueue;
    cv::Mat m_inputImage;
    cv::Mat m_resultImage;
    std::vector<Detection> m_detections;
    
    // 模型参数
    std::string m_modelPath;
    cv::Size m_inputSize;
    float m_confThreshold;
    float m_scoreThreshold;
    float m_nmsThreshold;
    bool m_useCuda;

public slots:
};
