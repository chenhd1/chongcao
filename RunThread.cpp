
#pragma once
#include "RunThread.h"
#include "cuda_config.h"  // 包含CUDA配置
#include <QDebug>
#include <onnxruntime_cxx_api.h>
#include <QQueue>
#include <QMutex>
#include <QWaitCondition>
#include <random>  // 添加随机数生成相关头文件
cv::Mat trackimg;
int showflag = 1;
int framecnt = 0;
RunThread::RunThread(InputQueue* inputQueue, ResultQueue* resultQueue,
    float* confidence, uint32_t lastCount, int camera_id, QObject* parent)
    : QThread(parent), m_stop(false), m_paused(false),
    inputQueue(inputQueue), resultQueue(resultQueue),
    m_confidence(confidence), m_lastCount(lastCount), camera_id(camera_id) {

    // 直接在构造函数中设置固定参数
    m_modelPath = "D:\\DLPlatform\\SaveEngine\\obb66.onnx";
    m_inputSize = cv::Size(640, 640);
    m_confThreshold = *confidence;  // 使用传入的置信度
    m_scoreThreshold = *confidence;
    m_nmsThreshold = 0.25f;
    m_useCuda = true;
    
    // 预分配图像缓冲区，减少运行时内存分配
    m_preprocessedImage = cv::Mat::zeros(m_inputSize, CV_32FC3);
    
    // 初始化内存池索引
    m_poolIndex = 0;
    
#ifdef USE_CUDA
    m_cudaInitialized = false;
    m_deviceInputBuffer = nullptr;
    m_deviceOutputBuffer = nullptr;
    m_inputBufferSize = 0;
    m_outputBufferSize = 0;
    
    // 初始化CUDA流
    if (m_useCuda) {
        initializeCuda();
    }
#endif

}

RunThread::~RunThread() {
    stop();
    wait();  // 等待线程完全退出
    
#ifdef USE_CUDA
    if (m_cudaInitialized) {
        cleanupCuda();
    }
#endif
}

void RunThread::stop() {
    QMutexLocker locker(&m_mutex);
    m_stop = true;
}

void RunThread::pause() {
    QMutexLocker locker(&m_mutex);
    m_paused = true;
}

void RunThread::resume() {
    QMutexLocker locker(&m_mutex);
    m_paused = false;
}


std::vector<Detection> RunThread::getDetections() const {
    // 直接返回副本，不使用互斥锁
    return m_detections;
}

float calculateIoU(const Detection& det1, const Detection& det2) {
    // 转换为左上角和右下角坐标
    float x1_1 = det1.x - det1.w / 2;
    float y1_1 = det1.y - det1.h / 2;
    float x2_1 = det1.x + det1.w / 2;
    float y2_1 = det1.y + det1.h / 2;

    float x1_2 = det2.x - det2.w / 2;
    float y1_2 = det2.y - det2.h / 2;
    float x2_2 = det2.x + det2.w / 2;
    float y2_2 = det2.y + det2.h / 2;

    // 计算交集区域
    float x1 = max(x1_1, x1_2);
    float y1 = max(y1_1, y1_2);
    float x2 = min(x2_1, x2_2);
    float y2 = min(y2_1, y2_2);

    // 检查是否有交集
    if (x2 < x1 || y2 < y1) return 0.0f;

    float intersection = (x2 - x1) * (y2 - y1);
    float area1 = (x2_1 - x1_1) * (y2_1 - y1_1);
    float area2 = (x2_2 - x1_2) * (y2_2 - y1_2);
    float unionArea = area1 + area2 - intersection;

    return intersection / unionArea;
}

// 计算旋转IoU (Rotated IoU)
float calculateRotatedIoU(const Detection& det1, const Detection& det2) {
    // 转换为OpenCV的RotatedRect格式
    cv::Scalar color1(0, 255, 0);
    cv::Scalar color2(255, 0, 0);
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
    //if (showflag)
    //{
    //    Mat temptrack = trackimg.clone();
    //    //获取顶点
    //    cv::Point2f vertices1[4];
    //    rect1.points(vertices1);

    //    //绘制旋转矩形
    //    for (int j = 0; j < 4; j++) {
    //        cv::line(temptrack, vertices1[j], vertices1[(j + 1) % 4], color1, 2);
    //    }
    //    //获取顶点
    //    cv::Point2f vertices2[4];
    //    rect2.points(vertices2);

    //    //绘制旋转矩形
    //    for (int j = 0; j < 4; j++) {
    //        cv::line(temptrack, vertices2[j], vertices2[(j + 1) % 4], color2, 2);
    //    }
    //    imshow("track", temptrack);
    //    waitKey(0);
    //}
    // 计算交集
    std::vector<cv::Point2f> intersectionPoints;
    cv::rotatedRectangleIntersection(rect1, rect2, intersectionPoints);

    if (intersectionPoints.empty()) {
        return 0.0f;
    }

    // 计算交集面积
    float intersectionArea = cv::contourArea(intersectionPoints);
    //cout << "intersectionArea:" << intersectionArea << endl;

    // 计算两个矩形的面积
    float area1 = rect1.size.width * rect1.size.height;
    float area2 = rect2.size.width * rect2.size.height;

    // 计算并集面积
    float unionArea = area1 + area2 - intersectionArea;
    //cout << "unionArea:" << unionArea << endl;

    // 返回IoU
    return intersectionArea / unionArea;
}

// 旋转框的NMS实现
std::vector<Detection> rotatedNMS(const std::vector<Detection>& detections, float nms_threshold = 0.5) {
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
                    if (iou > nms_threshold) {
                        is_suppressed[j] = true;
                    }
                }
            }
        }
    }
    catch (const std::exception& e) {
        std::cerr << "旋转NMS处理异常: " << e.what() << std::endl;
        return detections; // 出错时返回原始检测结果
    }
    catch (...) {
        std::cerr << "旋转NMS处理未知异常" << std::endl;
        return detections; // 出错时返回原始检测结果
    }

    return result;
}


void RunThread::run() {

    qDebug() << "loading model:" << QString::fromStdString(m_modelPath);

    // 初始化ONNX Runtime环境
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "OnnxModel");

    // 创建会话选项
    Ort::SessionOptions session_options;
    // 优化线程配置，平衡性能和资源使用
    if (camera_id == 1) {
        session_options.SetIntraOpNumThreads(4);  // 相机1使用2个线程
    } else {
        session_options.SetIntraOpNumThreads(4);  // 相机2使用1个线程
    }
    session_options.SetInterOpNumThreads(1);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    // 如果启用CUDA
    if (m_useCuda) {
        qDebug() << "trying to run on CUDA, camera_id:" << camera_id;
        OrtCUDAProviderOptions cuda_options;
        cuda_options.device_id = 0;  // 都使用GPU 0
        session_options.AppendExecutionProvider_CUDA(cuda_options);
    }

    // 创建会话 - 修复构造函数参数
    std::wstring widestr = std::wstring(m_modelPath.begin(), m_modelPath.end());
    Ort::Session session(env, widestr.c_str(), session_options);

    // 获取输入输出信息
    Ort::AllocatorWithDefaultOptions allocator;

    // 获取输入信息
    std::vector<const char*> input_names;
    std::vector<Ort::AllocatedStringPtr> input_names_ptr;
    std::vector<std::vector<int64_t>> input_shapes;
    bool isDynamicInputShape{};

    // 初始化模型信息（只需要做一次）
    initializeModelInfo(session, allocator, input_names, input_names_ptr,
        input_shapes, isDynamicInputShape);

    // 获取输出信息
    std::vector<const char*> output_names;
    std::vector<Ort::AllocatedStringPtr> output_names_ptr;
    std::vector<std::vector<int64_t>> output_shapes;
    int classNums = 1; // 默认只有一个类别（纸张）
    bool hasMask = false;

    initializeOutputInfo(session, allocator, output_names, output_names_ptr,
        output_shapes, classNums, hasMask);

    // 调整输入维度（如果是动态形状）
    std::vector<int64_t> input_dims = input_shapes[0];
    if (isDynamicInputShape) {
        input_dims[0] = 1;  // 批次大小为1
        input_dims[2] = m_inputSize.height;
        input_dims[3] = m_inputSize.width;
    }

    qDebug() << "input dims:" << input_dims[0] << input_dims[1] << input_dims[2] << input_dims[3];

    // 计算内存池大小
    size_t input_tensor_size = input_dims[0] * input_dims[1] * input_dims[2] * input_dims[3];
    size_t output_tensor_size = 0;
    if (!output_shapes.empty()) {
        output_tensor_size = 1;
        for (auto dim : output_shapes[0]) {
            output_tensor_size *= dim;
        }
    }
    
    // 初始化内存池
    initializeMemoryPool(input_tensor_size, output_tensor_size);
    
#ifdef USE_CUDA
    // 如果使用CUDA，分配设备内存
    if (m_useCuda && m_cudaInitialized) {
        allocateDeviceMemory(input_tensor_size * sizeof(float), output_tensor_size * sizeof(float));
    }
#endif

    // 创建内存信息（可以重复使用）
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    try {
        // 主处理循环 - 单相机处理
        while (!m_stop) {
            // 检查是否暂停
            if (m_paused) {
                QThread::msleep(10);
                continue;
            }

            cv::Mat currentImage;
            bool hasImage = false;
            
            // 处理相机的图像
            inputQueue->mtx.lock();
            if (!inputQueue->inputqueue.empty()) {
                currentImage = inputQueue->inputqueue.front();
                inputQueue->inputqueue.pop();
                hasImage = true;
            }
            inputQueue->mtx.unlock();
            
            // 如果队列没有图像，等待一下
            if (!hasImage) {
                QThread::msleep(1);  // 短暂等待
                continue;
            }
            
            // 处理相机的图像
            if (hasImage) {
                //qDebug() << "处理相机图像...";
                clock_t start = clock();
                processImage(currentImage, session, memory_info, input_names, output_names, 
                            input_dims, output_shapes, hasMask);
                clock_t end = clock();
                double inferenceTime = static_cast<double>(end - start) / CLOCKS_PER_SEC * 1000.0;
                qDebug() << "inference cost time:" << inferenceTime << "ms";
            }
        }
    }
    catch (const Ort::Exception& e) {
        qDebug() << "ONNX Runtime error:" << e.what();
    }
    catch (const std::exception& e) {
        qDebug() << "inference error:" << e.what();
    }
    catch (...) {
        qDebug() << "inference unknown error";
    }
}

// 初始化模型输入信息
void RunThread::initializeModelInfo(Ort::Session& session, Ort::AllocatorWithDefaultOptions& allocator,
                                   std::vector<const char*>& input_names, 
                                   std::vector<Ort::AllocatedStringPtr>& input_names_ptr,
                                   std::vector<std::vector<int64_t>>& input_shapes,
                                   bool& isDynamicInputShape) {
    size_t num_input_nodes = session.GetInputCount(); //输入数量
    for (size_t i = 0; i < num_input_nodes; ++i) 
    {
        // 输入名称
        auto input_name = session.GetInputNameAllocated(i, allocator);
        input_names.push_back(input_name.get());
        input_names_ptr.push_back(std::move(input_name));   
        
        // 输入类型和形状
        Ort::TypeInfo input_type_info = session.GetInputTypeInfo(i);
        std::vector<int64_t> input_tensor_shape = input_type_info.GetTensorTypeAndShapeInfo().GetShape();
        input_shapes.push_back(input_tensor_shape);
        
        isDynamicInputShape = false;
        if (input_tensor_shape[2] == -1 && input_tensor_shape[3] == -1)
        {
            qDebug() << "input shape";
            isDynamicInputShape = true;
        }
        
        qDebug() << "input point" << i << "name:" << input_name.get();
        qDebug() << "input point" << i << "shape:";
        for (const auto& dim : input_tensor_shape) {
            qDebug() << dim;
        }
    }
}

cv::Mat RunThread::preprocess_img(cv::Mat& img, int input_w, int input_h, std::vector<int>& padsize) {
    int w, h, x, y;
    float r_w = input_w / (img.cols * 1.0);
    float r_h = input_h / (img.rows * 1.0);
    if (r_h > r_w) {//宽大于高
        w = input_w;
        h = r_w * img.rows;
        x = 0;
        y = (input_h - h) / 2;
    }
    else {
        w = r_h * img.cols;
        h = input_h;
        x = (input_w - w) / 2;
        y = 0;
    }
    cv::Mat re(h, w, CV_8UC3);
    cv::resize(img, re, re.size(), 0, 0, cv::INTER_LINEAR);
    cv::Mat out(input_h, input_w, CV_8UC3, cv::Scalar(128, 128, 128));
    re.copyTo(out(cv::Rect(x, y, re.cols, re.rows)));
    padsize.push_back(h);
    padsize.push_back(w);
    padsize.push_back(y);
    padsize.push_back(x);
    //cv::imshow("out", out);
    //cv::waitKey(0);
    return out;
}


// 初始化模型输出信息
void RunThread::initializeOutputInfo(Ort::Session& session, Ort::AllocatorWithDefaultOptions& allocator,
                                    std::vector<const char*>& output_names, 
                                    std::vector<Ort::AllocatedStringPtr>& output_names_ptr,
                                    std::vector<std::vector<int64_t>>& output_shapes,
                                    int& classNums, bool& hasMask) {
    size_t num_output_nodes = session.GetOutputCount();
    if (num_output_nodes > 1)
    {
        hasMask = true;
        qDebug() << "实例分割模型";
    }
    else
        qDebug() << "object detection";
        
    for (size_t i = 0; i < num_output_nodes; ++i) 
    {
        // 输出名称
        auto output_name = session.GetOutputNameAllocated(i, allocator);
        output_names.push_back(output_name.get());
        output_names_ptr.push_back(std::move(output_name));
        
        // 输出类型和形状
        Ort::TypeInfo output_type_info = session.GetOutputTypeInfo(i);
        std::vector<int64_t> output_tensor_shape = output_type_info.GetTensorTypeAndShapeInfo().GetShape();
        output_shapes.push_back(output_tensor_shape);
        
        if (i == 0)
        {
            if (!hasMask)
                classNums = output_tensor_shape[1] - 4;
            else
                classNums = output_tensor_shape[1] - 4 - 32;
        }
        
        qDebug() << "output point" << i << "name:" << output_name.get();
        qDebug() << "output point" << i << "shape:";
        for (const auto& dim : output_tensor_shape) {
            qDebug() << dim;
        }
    }
}

// 处理单张图片
void RunThread::processImage(const cv::Mat& image, Ort::Session& session, 
                            Ort::MemoryInfo& memory_info,
                            const std::vector<const char*>& input_names,
                            const std::vector<const char*>& output_names,
                            const std::vector<int64_t>& input_dims,
                            const std::vector<std::vector<int64_t>>& output_shapes,
                            bool hasMask) {
    // 轻量级时间错开：为相机2添加小延迟
        if (camera_id == 2) {
            QThread::msleep(2);  // 2ms延迟，错开GPU访问时间
        }
    
    // 预处理图像 - 使用预分配缓冲区优化
    framecnt++;
    std::vector<int> padsize;

    cv::Mat tempimage = image;
    
    // 使用预分配的缓冲区进行图像预处理
    cv::Mat resized = preprocess_img(tempimage, 640, 640, padsize);
    //需注释
    //trackimg = image.clone();

    // 转换为浮点型并归一化
    cv::Mat blob;
    cv::dnn::blobFromImage(resized, blob, 1.0/255.0, m_inputSize, cv::Scalar(), true, false);
    
    // 使用内存池获取缓冲区
    size_t input_tensor_size = input_dims[0] * input_dims[1] * input_dims[2] * input_dims[3];
    float* input_buffer = getInputBuffer();
    
    if (input_buffer == nullptr) {
        qDebug() << "Failed to get input buffer from memory pool";
        return;
    }
    
    // 复制数据到内存池缓冲区
    memcpy(input_buffer, blob.data, input_tensor_size * sizeof(float));
    
    // 创建输入tensor
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, input_buffer, input_tensor_size,
        input_dims.data(), input_dims.size());
        
#ifdef USE_CUDA
    // 如果使用CUDA异步流，将数据异步传输到GPU
    if (m_useCuda && m_cudaInitialized && m_deviceInputBuffer) {
        CUDA_CHECK(cudaMemcpyAsync(m_deviceInputBuffer, input_buffer, 
                                  input_tensor_size * sizeof(float), 
                                  cudaMemcpyHostToDevice, m_cudaStream));
        
        // 同步CUDA流，确保数据传输完成
        CUDA_CHECK(cudaStreamSynchronize(m_cudaStream));
    }
#endif
    
    
    // 运行推理 - 使用异步流优化
    Ort::RunOptions run_options;
    // 为相机2设置更保守的运行选项
    if (camera_id == 2) {
        run_options.SetRunLogVerbosityLevel(0);  // 减少日志输出
    }
    
#ifdef USE_CUDA
    // 如果使用CUDA，设置异步执行
    if (m_useCuda && m_cudaInitialized) {
        // 设置CUDA流用于异步执行
        run_options.SetRunTag("async_inference");
    }
#endif
    
    std::vector<Ort::Value> output_tensors = session.Run(run_options, input_names.data(), &input_tensor, 1, output_names.data(), output_names.size());
    
#ifdef USE_CUDA
    // 如果使用CUDA异步流，同步等待推理完成
    if (m_useCuda && m_cudaInitialized) {
        CUDA_CHECK(cudaStreamSynchronize(m_cudaStream));
    }
#endif
    
    
    // 处理输出
    if (output_tensors.size() == 0) {
        qDebug() << "模型输出为空";
        return;
    }
    
    // 获取输出数据
    float* output_data = output_tensors[0].GetTensorMutableData<float>();
    auto output_shape = output_shapes[0];
    
    // 处理YOLOv8输出
    std::vector<Detection> results;
    
    // 输出形状为 [1, 5, 18900]
    int rows = output_shape[1];  // 5 (x, y, w, h, conf)
    int cols = output_shape[2];  // 18900 (检测框数量)
    
    // 获取原始图像尺寸
    float originalWidth = static_cast<float>(image.cols);
    float originalHeight = static_cast<float>(image.rows);
    
    // 计算缩放比例
    float scaleWidth = originalWidth / m_inputSize.width;
    float scaleHeight = originalHeight / m_inputSize.height;
    
    // 处理每个检测框
    for (int i = 0; i < cols; i++) {
        // 获取边界框坐标和置信度
        float x = output_data[0 * cols + i];
        float y = output_data[1 * cols + i];
        float w = output_data[2 * cols + i];
        float h = output_data[3 * cols + i];
        float conf = output_data[4 * cols + i];  // 置信度
        float angle = output_data[5 * cols + i];
        
        // 应用置信度阈值
        if (conf > m_scoreThreshold) {
            // 创建检测结果
            Detection det;
            det.class_id = 0;
            det.confidence = conf;
            // 将模型输出的坐标值直接作为归一化坐标使用
            det.x = x;
            det.y = y;
            det.w = w;
            det.h = h;
            det.angle = angle;
            
            results.push_back(det);
            qDebug() << QString("添加检测结果: 总数=%1").arg(results.size());
        }
    }
    
    // 应用非极大值抑制
    std::vector<Detection> nms_results;
    showflag = 0;
    nms_results=rotatedNMS(results, m_nmsThreshold);
    

    // 可选：显示结果
    //cv::imshow("result", resultImage);
    //cv::waitKey(0);  // 使用1毫秒延迟，允许窗口更新但不阻塞
    
    Result result;
    result.ResPic = image;
    result.nms_results = nms_results;
    result.padsize = padsize;  // 传递padsize信息
    result.camera_id = camera_id;  // 设置摄像头ID
    resultQueue->mtx.lock();
    resultQueue->resultsQueue.push(result);
    resultQueue->cv.wakeOne();  // 通知显示线程有新数据可用
    resultQueue->mtx.unlock();  // 解锁互斥锁
    
}

#ifdef USE_CUDA
// 初始化CUDA
bool RunThread::initializeCuda() {
    try {
        // 创建CUDA流
        CUDA_CHECK(cudaStreamCreate(&m_cudaStream));
        
        m_cudaInitialized = true;
        qDebug() << "CUDA stream initialized successfully for camera" << camera_id;
        return true;
    }
    catch (const std::exception& e) {
        qDebug() << "CUDA initialization error:" << e.what();
        return false;
    }
}

// 清理CUDA资源
void RunThread::cleanupCuda() {
    if (m_cudaInitialized) {
        if (m_deviceInputBuffer) {
            cudaFree(m_deviceInputBuffer);
            m_deviceInputBuffer = nullptr;
        }
        if (m_deviceOutputBuffer) {
            cudaFree(m_deviceOutputBuffer);
            m_deviceOutputBuffer = nullptr;
        }
        if (m_cudaStream) {
            cudaStreamDestroy(m_cudaStream);
        }
        m_cudaInitialized = false;
        qDebug() << "CUDA resources cleaned up for camera" << camera_id;
    }
}

// 分配设备内存
bool RunThread::allocateDeviceMemory(size_t inputSize, size_t outputSize) {
    if (!m_cudaInitialized) {
        return false;
    }
    
    try {
        // 分配输入缓冲区
        if (m_inputBufferSize < inputSize) {
            if (m_deviceInputBuffer) {
                CUDA_CHECK(cudaFree(m_deviceInputBuffer));
            }
            CUDA_CHECK(cudaMalloc(&m_deviceInputBuffer, inputSize));
            m_inputBufferSize = inputSize;
        }
        
        // 分配输出缓冲区
        if (m_outputBufferSize < outputSize) {
            if (m_deviceOutputBuffer) {
                CUDA_CHECK(cudaFree(m_deviceOutputBuffer));
            }
            CUDA_CHECK(cudaMalloc(&m_deviceOutputBuffer, outputSize));
            m_outputBufferSize = outputSize;
        }
        
        qDebug() << "Device memory allocated successfully for camera" << camera_id;
        return true;
    }
    catch (const std::exception& e) {
        qDebug() << "Device memory allocation error:" << e.what();
        return false;
    }
}
#endif

// 初始化内存池
void RunThread::initializeMemoryPool(size_t inputSize, size_t outputSize) {
    try {
        // 清空现有内存池
        m_inputMemoryPool.clear();
        m_outputMemoryPool.clear();
        
        // 预分配输入内存池
        for (size_t i = 0; i < MEMORY_POOL_SIZE; ++i) {
            m_inputMemoryPool.push_back(std::make_unique<float[]>(inputSize));
        }
        
        // 预分配输出内存池
        for (size_t i = 0; i < MEMORY_POOL_SIZE; ++i) {
            m_outputMemoryPool.push_back(std::make_unique<float[]>(outputSize));
        }
        
        qDebug() << "Memory pool initialized for camera" << camera_id 
                 << "with" << MEMORY_POOL_SIZE << "buffers";
    }
    catch (const std::exception& e) {
        qDebug() << "Memory pool initialization error:" << e.what();
    }
}

// 获取输入缓冲区
float* RunThread::getInputBuffer() {
    if (m_inputMemoryPool.empty()) {
        return nullptr;
    }
    
    size_t index = m_poolIndex % MEMORY_POOL_SIZE;
    m_poolIndex++;
    return m_inputMemoryPool[index].get();
}

// 获取输出缓冲区
float* RunThread::getOutputBuffer() {
    if (m_outputMemoryPool.empty()) {
        return nullptr;
    }
    
    size_t index = m_poolIndex % MEMORY_POOL_SIZE;
    return m_outputMemoryPool[index].get();
}

// 释放缓冲区（内存池模式下不需要实际释放）
void RunThread::releaseBuffer(float* buffer) {
    // 在内存池模式下，缓冲区会自动循环使用，不需要手动释放
    // 这个方法保留用于将来可能的扩展
}