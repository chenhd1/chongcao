#include "TensorRTThread.h"
#include <fstream>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <thread>
#include <numeric>

TensorRTThread::TensorRTThread(InputQueue* inputQueue, 
                               ResultQueue* resultQueue,
                               float* confidence,
                               uint32_t lastcount,
                               int camera_id,
                               const QString& enginePath,
                               QObject* parent)
    : QThread(parent)
    , m_inputQueue(inputQueue)
    , m_resultQueue(resultQueue)
    , m_confidence(confidence)
    , m_lastCount(lastcount)
    , m_cameraId(camera_id)
    , m_cudaStream(nullptr)
    , m_deviceInputBuffer(nullptr)
    , m_deviceOutputBuffer(nullptr)
    , m_hostInputBuffer(nullptr)
    , m_hostOutputBuffer(nullptr)
    , m_inputBufferSize(0)
    , m_outputBufferSize(0)
    , m_inputIndex(-1)
    , m_outputIndex(-1)
{
    // 初始化TensorRT
    if (!initializeTensorRT()) {
        qDebug() << "Failed to initialize TensorRT for camera" << m_cameraId;
        return;
    }
    
    // 加载引擎
    if (!loadEngine(enginePath)) {
        qDebug() << "Failed to load engine for camera" << m_cameraId;
        return;
    }
    
    // 分配缓冲区
    if (!allocateBuffers()) {
        qDebug() << "Failed to allocate buffers for camera" << m_cameraId;
        return;
    }
    
    // 对象跟踪器已移除，在DisplayThread中处理
    
    qDebug() << "TensorRTThread initialized successfully for camera" << m_cameraId;
}

TensorRTThread::~TensorRTThread() {
    stopThread();
    cleanup();
}

bool TensorRTThread::initializeTensorRT() {
    try {
        // 创建CUDA流
        CUDA_CHECK(cudaStreamCreate(&m_cudaStream));
        
        // 创建TensorRT运行时
        m_runtime.reset(createInferRuntime(m_logger));
        if (!m_runtime) {
            qDebug() << "Failed to create TensorRT runtime";
            return false;
        }
        
        qDebug() << "TensorRT initialized successfully for camera" << m_cameraId;
        return true;
    }
    catch (const std::exception& e) {
        qDebug() << "TensorRT initialization error:" << e.what();
        return false;
    }
}

bool TensorRTThread::loadEngine(const QString& enginePath) {
    try {
        // 读取引擎文件
        std::ifstream file(enginePath.toStdString(), std::ios::binary);
        if (!file.good()) {
            qDebug() << "Failed to open engine file:" << enginePath;
            return false;
        }
        
        file.seekg(0, std::ios::end);
        size_t size = file.tellg();
        file.seekg(0, std::ios::beg);
        
        std::vector<char> engineData(size);
        file.read(engineData.data(), size);
        file.close();
        
        // 反序列化引擎
        m_engine.reset(m_runtime->deserializeCudaEngine(engineData.data(), size));
        if (!m_engine) {
            qDebug() << "Failed to deserialize engine";
            return false;
        }
        
        // 创建执行上下文
        m_context.reset(m_engine->createExecutionContext());
        if (!m_context) {
            qDebug() << "Failed to create execution context";
            return false;
        }
        
        // 获取输入输出索引和维度
        const int numBindings = m_engine->getNbBindings();
        for (int i = 0; i < numBindings; ++i) {
            if (m_engine->bindingIsInput(i)) {
                m_inputIndex = i;
                auto dims = m_engine->getBindingDimensions(i);
                m_inputDims.clear();
                for (int j = 0; j < dims.nbDims; ++j) {
                    m_inputDims.push_back(dims.d[j]);
                }
            } else {
                m_outputIndex = i;
                auto dims = m_engine->getBindingDimensions(i);
                m_outputDims.clear();
                for (int j = 0; j < dims.nbDims; ++j) {
                    m_outputDims.push_back(dims.d[j]);
                }
            }
        }
        
        qDebug() << "Engine loaded successfully for camera" << m_cameraId;
        qDebug() << "Input dims:" << m_inputDims[0] << "x" << m_inputDims[1] << "x" << m_inputDims[2] << "x" << m_inputDims[3];
        qDebug() << "Output dims:" << m_outputDims[0] << "x" << m_outputDims[1] << "x" << m_outputDims[2];
        
        return true;
    }
    catch (const std::exception& e) {
        qDebug() << "Engine loading error:" << e.what();
        return false;
    }
}

bool TensorRTThread::allocateBuffers() {
    try {
        // 计算缓冲区大小
        m_inputBufferSize = 1;
        for (auto dim : m_inputDims) {
            m_inputBufferSize *= dim;
        }
        m_inputBufferSize *= sizeof(float);
        
        m_outputBufferSize = 1;
        for (auto dim : m_outputDims) {
            m_outputBufferSize *= dim;
        }
        m_outputBufferSize *= sizeof(float);
        
        // 分配设备内存
        CUDA_CHECK(cudaMalloc(&m_deviceInputBuffer, m_inputBufferSize));
        CUDA_CHECK(cudaMalloc(&m_deviceOutputBuffer, m_outputBufferSize));
        
        // 分配主机内存
        CUDA_CHECK(cudaMallocHost(&m_hostInputBuffer, m_inputBufferSize));
        CUDA_CHECK(cudaMallocHost(&m_hostOutputBuffer, m_outputBufferSize));
        
        qDebug() << "Buffers allocated successfully for camera" << m_cameraId;
        qDebug() << "Input buffer size:" << m_inputBufferSize << "bytes";
        qDebug() << "Output buffer size:" << m_outputBufferSize << "bytes";
        
        return true;
    }
    catch (const std::exception& e) {
        qDebug() << "Buffer allocation error:" << e.what();
        return false;
    }
}

void TensorRTThread::cleanup() {
    // 清理CUDA资源
    if (m_deviceInputBuffer) {
        cudaFree(m_deviceInputBuffer);
        m_deviceInputBuffer = nullptr;
    }
    if (m_deviceOutputBuffer) {
        cudaFree(m_deviceOutputBuffer);
        m_deviceOutputBuffer = nullptr;
    }
    if (m_hostInputBuffer) {
        cudaFreeHost(m_hostInputBuffer);
        m_hostInputBuffer = nullptr;
    }
    if (m_hostOutputBuffer) {
        cudaFreeHost(m_hostOutputBuffer);
        m_hostOutputBuffer = nullptr;
    }
    if (m_cudaStream) {
        cudaStreamDestroy(m_cudaStream);
        m_cudaStream = nullptr;
    }
    
    // 清理TensorRT资源
    m_context.reset();
    m_engine.reset();
    m_runtime.reset();
    
    qDebug() << "Resources cleaned up for camera" << m_cameraId;
}

void TensorRTThread::stopThread() {
    m_running = false;
    if (isRunning()) {
        wait(5000); // 等待5秒
        if (isRunning()) {
            terminate(); // 强制终止
            wait(1000);
        }
    }
}

void TensorRTThread::pauseThread() {
    m_paused = true;
}

void TensorRTThread::resumeThread() {
    m_paused = false;
    m_pauseCondition.wakeAll();
}

void TensorRTThread::run() {
    m_running = true;
    
    qDebug() << "TensorRT inference thread started for camera" << m_cameraId;
    
    while (m_running) {
        // 检查暂停状态
        if (m_paused) {
            QMutexLocker locker(&m_pauseMutex);
            m_pauseCondition.wait(&m_pauseMutex);
            continue;
        }
        
        // 从输入队列获取图像
        cv::Mat image;
        m_inputQueue->mtx.lock();
        if (m_inputQueue->inputqueue.empty()) {
            m_inputQueue->cv.wait(&m_inputQueue->mtx); // 等待100ms
            m_inputQueue->mtx.unlock();
            continue;
        }
        
        image = m_inputQueue->inputqueue.front();
        m_inputQueue->inputqueue.pop();
        m_inputQueue->mtx.unlock();
        
        if (image.empty()) {
            continue;
        }
        
        // 为第二个摄像头添加轻微延迟以避免资源冲突
        //if (m_cameraId == 2) {
        //    std::this_thread::sleep_for(std::chrono::milliseconds(1));
        //}
        
        try {
            
            // 预处理图像
            if (!preprocessImage(image, m_hostInputBuffer)) {
                qDebug() << "Failed to preprocess image for camera" << m_cameraId;
                continue;
            }
            auto startTime = clock();
            // 将输入数据传输到GPU
            CUDA_CHECK(cudaMemcpyAsync(m_deviceInputBuffer, m_hostInputBuffer, 
                                      m_inputBufferSize, cudaMemcpyHostToDevice, m_cudaStream));
            
            // 设置绑定
            void* bindings[] = {m_deviceInputBuffer, m_deviceOutputBuffer};
            
            // 执行推理
            bool success = m_context->enqueueV2(bindings, m_cudaStream, nullptr);
            if (!success) {
                qDebug() << "Inference failed for camera" << m_cameraId;
                continue;
            }
            
            // 将输出数据传输回CPU
            CUDA_CHECK(cudaMemcpyAsync(m_hostOutputBuffer, m_deviceOutputBuffer, 
                                      m_outputBufferSize, cudaMemcpyDeviceToHost, m_cudaStream));
            
            // 同步CUDA流
            CUDA_CHECK(cudaStreamSynchronize(m_cudaStream));
            
            // 后处理
            std::vector<Detection> detections = postprocessOutput(m_hostOutputBuffer, image);
            // 计算推理时间
            auto endTime = clock();
            auto duration = endTime - startTime;
            //cout << "camera " << m_cameraId << " inference time:" << duration << " ms" << endl;
            // 应用NMS
            std::vector<Detection> nmsResults = performNMS(detections);
            
            // 不在此处进行对象跟踪，直接传递检测结果到DisplayThread
            // 绘制检测结果（可选，也可以在DisplayThread中绘制）
            cv::Mat resultImage = image.clone(); // 传递原图，让DisplayThread处理绘制
            auto nmsendtime = clock();
            auto nmsduration = nmsendtime - endTime;
            cout << "camera " << m_cameraId << " all time:" << duration << " ms" << endl;
            // 更新平均推理时间
            
            // 每100帧打印一次性能统计
            if (m_frameCount % 100 == 0) {
                //qDebug() << "Camera" << m_cameraId << "- Avg inference time:" << m_avgInferenceTime << "ms";
            }
            //Sleep(50);
            // 创建结果并发送到结果队列
            Result result;
            result.ResPic = resultImage;
            result.nms_results = nmsResults;
            result.camera_id = m_cameraId;
            // 使用letterbox预处理的padding信息
            if (m_padInfo.size() >= 4) {
                result.padsize = m_padInfo; // [resized_h, resized_w, pad_y, pad_x]
            } else {
                result.padsize = {0, 0, 0, 0}; // 默认值
            }
            
            m_resultQueue->mtx.lock();
            m_resultQueue->resultsQueue.push(result);
            m_resultQueue->cv.wakeOne();
            m_resultQueue->mtx.unlock();
            
        }
        catch (const std::exception& e) {
            qDebug() << "Inference error for camera" << m_cameraId << ":" << e.what();
        }
    }
    
    qDebug() << "TensorRT inference thread stopped for camera" << m_cameraId;
}

bool TensorRTThread::preprocessImage(const cv::Mat& image, float* inputBuffer) {
    try {
        // Letterbox预处理：保持宽高比并居中填充
        int input_w = m_inputSize.width;
        int input_h = m_inputSize.height;
        
        // 固定缩放比例为2
        float scale = 0.5f;
        
        int w = image.cols * scale;
        int h = image.rows * scale;
        int x = (input_w - w) / 2;
        int y = (input_h - h) / 2;
        
        // 确保缩放后的尺寸不超过输入尺寸
        if (w > input_w) {
            w = input_w;
            x = 0;
        }
        if (h > input_h) {
            h = input_h;
            y = 0;
        }
        
        // 先缩放到计算出的尺寸
        cv::Mat resized(h, w, CV_8UC3);
        cv::resize(image, resized, resized.size(), 0, 0, cv::INTER_LINEAR);
        
        // 创建目标尺寸的图像，用灰色填充
        cv::Mat letterboxed(input_h, input_w, CV_8UC3, cv::Scalar(128, 128, 128));
        
        // 将缩放后的图像复制到中心位置
        resized.copyTo(letterboxed(cv::Rect(x, y, resized.cols, resized.rows)));
        
        // 转换为RGB（如果需要）
        cv::Mat rgb;
        if (letterboxed.channels() == 3) {
            cv::cvtColor(letterboxed, rgb, cv::COLOR_BGR2RGB);
        } else {
            rgb = letterboxed;
        }
        // 归一化到[0,1]
        cv::Mat normalized;
        rgb.convertTo(normalized, CV_32F, 1.0 / 255.0);
        
        // 转换为CHW格式
        std::vector<cv::Mat> channels(3);
        cv::split(normalized, channels);
        
        int channelSize = input_w * input_h;
        for (int c = 0; c < 3; ++c) {
            std::memcpy(inputBuffer + c * channelSize, channels[c].data, channelSize * sizeof(float));
        }
        
        // 保存padding信息用于后处理（可选）
        m_padInfo = {h, w, y, x};  // [resized_h, resized_w, pad_y, pad_x]
        
        return true;
    }
    catch (const std::exception& e) {
        qDebug() << "Preprocessing error:" << e.what();
        return false;
    }
}

std::vector<Detection> TensorRTThread::postprocessOutput(float* outputBuffer, const cv::Mat& originalImage) {
    std::vector<Detection> detections;
    
    try {
        // 输出格式为 [1, 6, N] (x, y, w, h, conf, angle)
        // 数据按行存储：[x1, x2, ..., xN, y1, y2, ..., yN, w1, w2, ..., wN, ...]
        int numDetections = m_outputDims[2];
        int numAttributes = m_outputDims[1];
        

        
        for (int i = 0; i < numDetections; ++i) {
            float x = outputBuffer[0 * numDetections + i];
            float y = outputBuffer[1 * numDetections + i];
            float w = outputBuffer[2 * numDetections + i];
            float h = outputBuffer[3 * numDetections + i];
            float conf = outputBuffer[4 * numDetections + i];
            float angle = (numAttributes > 5) ? outputBuffer[5 * numDetections + i] : 0.0f;
            
            if (conf > *m_confidence) {
                Detection det;
                det.class_id = 0; // 假设单类检测
                det.confidence = conf;
                
                // 设置时间戳
                auto now = std::chrono::high_resolution_clock::now();
                auto duration = now.time_since_epoch();
                det.timestamp = std::chrono::duration_cast<std::chrono::milliseconds>(duration).count();
                
                // 直接使用模型输出的640x640坐标，不进行转换
                // 让DisplayThread统一处理坐标转换，避免双重转换
                det.x = x;
                det.y = y;
                det.w = w;
                det.h = h;
                
                det.angle = angle;
                
                detections.push_back(det);
            }
        }
    }
    catch (const std::exception& e) {
        qDebug() << "Postprocessing error:" << e.what();
    }
    
    return detections;
}

std::vector<Detection> TensorRTThread::performNMS(const std::vector<Detection>& detections) {
    std::vector<Detection> result;
    if (detections.empty()) return result;

    // 按置信度排序（降序）
    std::vector<Detection> sorted_dets = detections;
    std::sort(sorted_dets.begin(), sorted_dets.end(),
        [](const Detection& a, const Detection& b) { return a.confidence > b.confidence; });

    std::vector<bool> is_suppressed(sorted_dets.size(), false);

    try {
        for (size_t i = 0; i < sorted_dets.size(); ++i) {
            if (is_suppressed[i]) continue;

            result.push_back(sorted_dets[i]);

            for (size_t j = i + 1; j < sorted_dets.size(); ++j) {
                if (is_suppressed[j]) continue;

                // 如果两个框属于同一类别且旋转IoU大于阈值，则抑制
                if (sorted_dets[i].class_id == sorted_dets[j].class_id) {
                    float iou = calculateRotatedIoU(sorted_dets[i], sorted_dets[j]);
                    if (iou > m_nmsThreshold) {
                        is_suppressed[j] = true;
                    }
                }
            }
        }
    }
    catch (const std::exception& e) {
        qDebug() << "旋转NMS处理异常:" << e.what();
        return detections; // 出错时返回原始检测结果
    }
    catch (...) {
        qDebug() << "旋转NMS处理未知异常";
        return detections; // 出错时返回原始检测结果
    }
    
    return result;
}

float TensorRTThread::calculateRotatedIoU(const Detection& det1, const Detection& det2) {
    // 转换为OpenCV的RotatedRect格式
    cv::RotatedRect rect1(
        cv::Point2f(det1.x, det1.y),
        cv::Size2f(det1.w, det1.h),
        det1.angle * 180.0f / CV_PI  // 转换为角度
    );

    cv::RotatedRect rect2(
        cv::Point2f(det2.x, det2.y),
        cv::Size2f(det2.w, det2.h),
        det2.angle * 180.0f / CV_PI  // 转换为角度
    );

    // 计算交集
    std::vector<cv::Point2f> intersectionPoints;
    cv::rotatedRectangleIntersection(rect1, rect2, intersectionPoints);

    if (intersectionPoints.empty()) {
        return 0.0f;
    }

    // 计算交集面积
    float intersectionArea = cv::contourArea(intersectionPoints);

    // 计算两个矩形的面积
    float area1 = rect1.size.width * rect1.size.height;
    float area2 = rect2.size.width * rect2.size.height;

    // 计算并集面积
    float unionArea = area1 + area2 - intersectionArea;

    // 返回IoU
    return intersectionArea / unionArea;
}

cv::Mat TensorRTThread::drawDetections(const cv::Mat& image, const std::vector<Detection>& detections) {
    cv::Mat result = image.clone();
    
    for (const auto& det : detections) {
        // 转换归一化坐标到像素坐标
        int x = static_cast<int>(det.x * image.cols);
        int y = static_cast<int>(det.y * image.rows);
        int w = static_cast<int>(det.w * image.cols);
        int h = static_cast<int>(det.h * image.rows);
        
        // 绘制边界框
        cv::Rect rect(x - w/2, y - h/2, w, h);
        cv::rectangle(result, rect, cv::Scalar(0, 255, 0), 2);
        
        // 绘制置信度
        std::string label = "Conf: " + std::to_string(det.confidence).substr(0, 4);
        cv::putText(result, label, cv::Point(rect.x, rect.y - 10), 
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
    }
    
    return result;
}