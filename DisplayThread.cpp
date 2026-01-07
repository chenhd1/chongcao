#include "DisplayThread.h"
#include <algorithm>
float letter_offset = 0.21875;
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

displayThread::displayThread(ResultQueue* resultQueue, int camera_id) : resultQueue(resultQueue), camera_id(camera_id) {
}
void displayThread::run() {
    // 初始化三个追踪器，分别使用不同的计数线位置，并传入camera_id
    tracker1 = DisplayObjectTracker(camera_id, 0.05, 20, 0.25, 0.3875, 640);  // 计数线位置在55%
    tracker2 = DisplayObjectTracker(camera_id, 0.05, 20, 0.25, 0.5, 640);  // 计数线位置在65%
    tracker3 = DisplayObjectTracker(camera_id, 0.05, 20, 0.25, 0.6125, 640);  // 计数线位置在75%
    
    std::vector<uint32_t> counters = { 0 };
    tracker1.setclasscount(counters);
    tracker2.setclasscount(counters);
    tracker3.setclasscount(counters);
    int tcnt = 0;
    while (!m_stop) {
        resultQueue->mtx.lock();
        while (resultQueue->resultsQueue.empty()) {
            resultQueue->cv.wait(&resultQueue->mtx);
        }
        while (!resultQueue->resultsQueue.empty()) {
            clock_t start = clock();
            Result current_result = resultQueue->resultsQueue.front();
            Mat frame = current_result.ResPic;
            std::vector<int> padsize = current_result.padsize;
            int result_camera_id = current_result.camera_id;

            // 只处理当前DisplayThread对应的camera_id的结果
            if (result_camera_id == camera_id) {
                // 使用三个追踪器分别进行追踪
                vector<Detection> tracked_detections1 = tracker1.update(current_result.nms_results);
                vector<Detection> tracked_detections2 = tracker2.update(current_result.nms_results);
                vector<Detection> tracked_detections3 = tracker3.update(current_result.nms_results);
                
                // 获取三个追踪器的计数结果
                auto class_counts1 = tracker1.getCounts();
                auto class_counts2 = tracker2.getCounts();
                auto class_counts3 = tracker3.getCounts();
                
                // 检查line1(0.3875)和line3(0.6125)之间是否有检测框的中心点
                bool has_detection_between_lines = false;
                float line1_pos = 0.3875;  // tracker1的centerline位置
                float line3_pos = 0.6125;  // tracker3的centerline位置
                
                for (const auto& detection : current_result.nms_results) {
                    // 将检测框中心点坐标转换为原始图像坐标
                    float original_x = detection.x;
                    
                    // 检查中心点是否在line1和line3之间
                    if (original_x > line1_pos*640 && original_x < line3_pos*640) {
                        has_detection_between_lines = true;
                        break;
                    }
                }
                
                // 如果line1和line3之间没有检测框，进行对齐
                if (!has_detection_between_lines) {
                    uint32_t max_count = max(max(class_counts1[0], class_counts2[0]), class_counts3[0]);
                    tracker1.alignCount(max_count);
                    tracker2.alignCount(max_count);
                    tracker3.alignCount(max_count);
                    cout << "相机" << camera_id << "检测到line1和line3之间无目标，进行计数对齐，对齐值=" << max_count << endl;
                }
                
                // 取三个追踪器的最大值作为sendCount的参数
                uint32_t max_count = max(class_counts1[0], class_counts2[0]);
                max_count = max(max_count, class_counts3[0]);
                std::vector<pair<int, uint32_t>> tempcnt;
                pair<int, uint32_t> cnt = { 0, max_count };
               
                tempcnt.push_back(cnt);
                
                record confidence_record;
                confidence_record.object_id = -1;
                
                // 使用tracker2的检测结果进行绘制（中间的追踪器）
                drawDetections(frame, tracked_detections2, padsize, class_counts1[0], class_counts2[0], class_counts3[0]);

                
                if (camera_id == 1)
                {
                    tcnt++;
                    string path = "D:\\DLPlatform\\result1\\camera" + to_string(camera_id) + "_frame" + to_string(tcnt);
                    path += "__" + to_string(max_count) + ".jpg";
                    cv::imwrite(path, frame);
                }
                else
                {
                    tcnt++;
                    string path = "D:\\DLPlatform\\result2\\camera" + to_string(camera_id) + "_frame" + to_string(tcnt);
                    path += "__" + to_string(max_count) + ".jpg";
                    //cv::imwrite(path, frame);
                }

                emit SendMat(frame);
                emit SendCount(tempcnt);
            }
            
            resultQueue->resultsQueue.pop();
            clock_t end = clock();
            cout << "tracker cost time:" << end - start << endl;
        }
        resultQueue->mtx.unlock();
    }
}

void displayThread::onStop() {
    m_stop = true;
}
void displayThread::onStart() {
    m_stop = false;
}
void displayThread::countChange(int count) {
    this->count = count;
}

void displayThread::drawDetections(cv::Mat& image, const std::vector<Detection>& detections, const std::vector<int>& padsize, uint32_t count1, uint32_t count2, uint32_t count3) {
    cv::Scalar color(0, 255, 0);  // 

    // 绘制三条计数线
    int centerX1 = image.cols * 0.3;  // 第一个追踪器的计数线
    int centerX2 = image.cols * 0.5;  // 第二个追踪器的计数线
    int centerX3 = image.cols * 0.7;  // 第三个追踪器的计数线
    
    cv::Scalar color1(255, 0, 0);    // 蓝色线
    cv::Scalar color2(0, 255, 0);    // 绿色线
    cv::Scalar color3(0, 0, 255);    // 红色线
    
    cv::line(image, cv::Point(centerX1, 0), cv::Point(centerX1, image.rows), color1, 2);
    cv::line(image, cv::Point(centerX2, 0), cv::Point(centerX2, image.rows), color2, 2);
    cv::line(image, cv::Point(centerX3, 0), cv::Point(centerX3, image.rows), color3, 2);
    
    // 在画面左上角显示三个追踪器的结果
    cv::Scalar text_color(255, 255, 255);  // 白色文字
    cv::Scalar bg_color(0, 0, 0);          // 黑色背景
    
    // 绘制背景矩形
    cv::rectangle(image, cv::Point(10, 10), cv::Point(300, 120), bg_color, -1);
    
    // 显示三个追踪器的计数结果
    std::string text1 = "Tracker1(30%): " + std::to_string(count1);
    std::string text2 = "Tracker2(50%): " + std::to_string(count2);
    std::string text3 = "Tracker3(70%): " + std::to_string(count3);
    std::string text_max = "Max Count: " + std::to_string(max(max(count1, count2), count3));
    
    cv::putText(image, text1, cv::Point(15, 30), cv::FONT_HERSHEY_SIMPLEX, 0.6, color1, 2);
    cv::putText(image, text2, cv::Point(15, 55), cv::FONT_HERSHEY_SIMPLEX, 0.6, color2, 2);
    cv::putText(image, text3, cv::Point(15, 80), cv::FONT_HERSHEY_SIMPLEX, 0.6, color3, 2);
    cv::putText(image, text_max, cv::Point(15, 105), cv::FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2);

    // ��padsize��ȡletterbox������[h, w, y, x]
    if (padsize.size() >= 4) {
        int resized_h = padsize[0];  // ���ź�ĸ߶�
        int resized_w = padsize[1];  // ���ź�Ŀ���
        int pad_y = padsize[2];      // ��ֱ���ƫ��
        int pad_x = padsize[3];      // ˮƽ���ƫ��
        
        // �����640x640ģ�������ԭʼͼ���ת������
        float scale_x = static_cast<float>(image.cols) / resized_w;
        float scale_y = static_cast<float>(image.rows) / resized_h;
        
        // 
        for (size_t i = 0; i < detections.size(); i++) {
            const auto& det = detections[i];

            // ��ģ���������ת��Ϊԭʼͼ������
            // 从640x640模型坐标转换为原始图像坐标
            // 1. 先减去padding，得到实际图像在640x640中的坐标
            float x_in_resized = det.x - pad_x;
            float y_in_resized = det.y - pad_y;
            
            // 2. 然后缩放到原始图像尺寸
            float x = x_in_resized * scale_x;
            float y = y_in_resized * scale_y;
            float w = det.w * scale_x;
            float h = det.h * scale_y;
            
            // 角度处理：假设模型输出的是弧度，转换为度数
            float angle = det.angle;

            // 
            cv::RotatedRect rotRect(
                cv::Point2f(x, y),
                cv::Size2f(w, h),
                angle * 180.0f / CV_PI
            );

            // 
            cv::Point2f vertices[4];
            rotRect.points(vertices);

            // 
            for (int j = 0; j < 4; j++) {
                cv::line(image, vertices[j], vertices[(j + 1) % 4], color, 2);
            }

            // 
            cv::circle(image, cv::Point2f(x, y), 3, color, -1);

            // 
            std::string label = cv::format("ID:%d Conf:%.2f Track:%d",
                i + 1, det.confidence, det.track_id);

            // 
            cv::Point label_pos(vertices[0].x, vertices[0].y - 10);
            cv::putText(image, label, label_pos,
                cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 2);
        }
    } else {
        // ���padsize��Ϣ��������ʹ��ԭ���ļ����ŷ�ʽ
        for (size_t i = 0; i < detections.size(); i++) {
            const auto& det = detections[i];

            float scale_x = static_cast<float>(image.cols) / 640;
            float scale_y = static_cast<float>(image.rows) / 640;

            float x = det.x * scale_x;
            float y = det.y * scale_y;
            float w = det.w * scale_x;
            float h = det.h * scale_y;
            float angle = det.angle;

            cv::RotatedRect rotRect(
                cv::Point2f(x, y),
                cv::Size2f(w, h),
                angle * 180.0f / CV_PI
            );

            cv::Point2f vertices[4];
            rotRect.points(vertices);

            for (int j = 0; j < 4; j++) {
                cv::line(image, vertices[j], vertices[(j + 1) % 4], color, 2);
            }

            cv::circle(image, cv::Point2f(x, y), 3, color, -1);

            std::string label = cv::format("ID:%d Conf:%.2f Track:%d",
                i + 1, det.confidence, det.track_id);

            cv::Point label_pos(vertices[0].x, vertices[0].y - 10);
            cv::putText(image, label, label_pos,
                cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 2);
        }
    }
}

void displayThread::clearcount()
{
    std::vector<uint32_t> counters = { 0 };
    tracker1.setclasscount(counters);
    tracker2.setclasscount(counters);
    tracker3.setclasscount(counters);
}
void displayThread::setcount(std::vector<uint32_t> t)
{
    tracker1.setclasscount(t);
    tracker2.setclasscount(t);
    tracker3.setclasscount(t);
}

