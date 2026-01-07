#pragma once
#include <QThread>
#include "struct.h" // ����ResultQueue�Ķ�����struct.h��
#include <QtNetwork/qtcpsocket.h>
#include <qimage.h>
#include <chrono>  // 添加时间戳支持

float calculateRotatedIoU(const Detection& det1, const Detection& det2);

class DisplayObjectTracker {
private:
    int next_id;
    int camera_id;  // 添加相机ID成员变量
    std::vector<Detection> prev_detections;
    std::map<int, uint32_t> class_counts;  // ÿ�����ļ���
    float iou_threshold;
    int max_frames_to_skip;
    std::map<int, int> disappeared;  // ��¼ÿ��ID��ʧ��֡��
    float count_threshold;  // �������Ŷ���ֵ��ֻ�г�������ֵ��Ŀ��Żᱻ����
    std::set<int> counted_ids;  // ��¼�Ѿ������ĸ���ID
    std::set<int> active_ids;   // ��ǰ��Ծ��ID����
    float center_line;          // ͼ������λ�ã���һ�����꣬��Χ0-1��
    std::map<int, bool> crossed_center;  // ��¼ÿ��ID�Ƿ��Ѿ���������
    std::map<int, float> last_x_pos;     // ��¼ÿ��ID��һ֡��x����
    int img_width;              // ����ͼ������ֶ�
    std::vector<CrossingRecord> crossing_records;
    std::map<int, double> track_timestamps;  // 记录每个ID的创建时间戳
    static inline const double MAX_TRACK_LIFETIME_MS = 5000.0;  // 最大跟踪生命周期5秒

    // �����˶�״̬����
    struct TrackState {
        float vx, vy;       // �ٶ�
        float angle_velocity; // ���ٶ�
        cv::Point2f predicted_pos; // Ԥ��λ��
        float predicted_angle;     // Ԥ��Ƕ�
    };
    std::map<int, TrackState> track_states;

    // 获取当前时间戳（毫秒）
    double getCurrentTimeMs() {
        auto now = std::chrono::high_resolution_clock::now();
        auto duration = now.time_since_epoch();
        return std::chrono::duration_cast<std::chrono::milliseconds>(duration).count();
    }

public:
    DisplayObjectTracker(int cam_id = 0, float iou_thresh = 0.1, int max_skip = 3, float conf_thresh = 0.25, float center = 0.65, int width = 640) :
        camera_id(cam_id), next_id((cam_id == 1) ? 22 : (cam_id == 2) ? 34 : 0), iou_threshold(iou_thresh), max_frames_to_skip(max_skip),
        count_threshold(conf_thresh), center_line(center), img_width(width) {}

    // ���¸����������ش��и���ID�ļ����
    std::vector<Detection> update(const std::vector<Detection>& detections) {
        std::vector<Detection> tracked_detections = detections;
        //cout << "new frame-----------------------------------" << endl;
        if (prev_detections.empty()) {
            double current_time = getCurrentTimeMs();
            for (auto& det : tracked_detections) {
                det.track_id = next_id++;
                det.timestamp = current_time;
                active_ids.insert(det.track_id);  //
                track_timestamps[det.track_id] = current_time;  // 记录创建时间

                //
                last_x_pos[det.track_id] = det.x;

                //
                crossed_center[det.track_id] = !(det.x > center_line);
            }
            prev_detections = tracked_detections;
            return tracked_detections;
        }

        //
        std::vector<std::vector<float>> iou_matrix(tracked_detections.size(),
            std::vector<float>(prev_detections.size(), 0));

        // 根据相机ID设置偏移量
        int x_offset = (camera_id == 1) ? 33 : (camera_id == 2) ? 34 : 0;
        int y_offset = (camera_id == 1) ? 0 : (camera_id == 2) ? 5 : 0;
        for (size_t i = 0; i < tracked_detections.size(); i++) {
            for (size_t j = 0; j < prev_detections.size(); j++) {
                //
                tracked_detections[i].x += x_offset;
                iou_matrix[i][j] = calculateRotatedIoU(tracked_detections[i], prev_detections[j]);
                tracked_detections[i].x -= x_offset;
                //tracked_detections[i].y -= y_offset;
                if (camera_id == 2)
                {
                    //cout << "x offset:" << prev_detections[j].x - tracked_detections[i].x << endl;
                    //cout << "iou_matrix[i][j]:" << iou_matrix[i][j] << endl;
                }
                //cout << "----------------" << endl;
            }
        }

        //
        std::vector<bool> assigned_detections(tracked_detections.size(), false);
        std::vector<bool> assigned_tracks(prev_detections.size(), false);

        // 
        //
        //cout << "iou_threshold" << iou_threshold << endl;
        std::vector<std::tuple<float, int, int>> matches;
        for (size_t i = 0; i < tracked_detections.size(); i++) {
            for (size_t j = 0; j < prev_detections.size(); j++) {
                if (iou_matrix[i][j] > iou_threshold) {
                    matches.push_back(std::make_tuple(iou_matrix[i][j], i, j));
                }
            }
        }

        //
        std::sort(matches.begin(), matches.end(),
            [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });

        //
        double current_time = getCurrentTimeMs();
        for (const auto& match : matches) {
            int i = std::get<1>(match);
            int j = std::get<2>(match);

            if (!assigned_detections[i] && !assigned_tracks[j]) {
                tracked_detections[i].track_id = prev_detections[j].track_id;
                tracked_detections[i].timestamp = current_time;  // 更新时间戳
                assigned_detections[i] = true;
                assigned_tracks[j] = true;
                //cout << "get last id:" << tracked_detections[i].track_id << endl;

                //
                disappeared[tracked_detections[i].track_id] = 0;
                track_timestamps[tracked_detections[i].track_id] = current_time;  // 更新创建时间

                //
                int track_id = tracked_detections[i].track_id;
                float current_x = tracked_detections[i].x;
                float prev_x = last_x_pos[track_id];

                // 
                float pixel_prev_x = prev_x;
                float pixel_current_x = current_x;
                float pixel_center_line = center_line * img_width;

                if (!crossed_center[track_id] && pixel_prev_x > pixel_center_line && pixel_current_x <= pixel_center_line) {
                    crossed_center[track_id] = true;

                    //
                    cout << "track_id:" << track_id << endl;
                    CrossingRecord record;
                    record.track_id = track_id;
                    record.class_id = tracked_detections[i].class_id;
                    record.confidence = tracked_detections[i].confidence;
                    crossing_records.push_back(record);

                    if (counted_ids.find(track_id) == counted_ids.end()) {
                        class_counts[tracked_detections[i].class_id]++;
                        counted_ids.insert(track_id);  

                    }
                    else {
                    }
                }

                last_x_pos[track_id] = current_x;
            }
        }

        // Ϊδ����ļ�ⴴ���µĸ���ID
        for (size_t i = 0; i < tracked_detections.size(); i++) {
            if (!assigned_detections[i]) {
                tracked_detections[i].track_id = next_id++;
                tracked_detections[i].timestamp = current_time;
                active_ids.insert(tracked_detections[i].track_id);  // ��¼�µĻ�ԾID
                track_timestamps[tracked_detections[i].track_id] = current_time;  // 记录创建时间

                // ��ʼ����Ŀ���λ�����Խ״̬
                last_x_pos[tracked_detections[i].track_id] = tracked_detections[i].x;
                crossed_center[tracked_detections[i].track_id] = !(tracked_detections[i].x > center_line);
            }
        }

        // ������ʧ�ĸ���
        std::set<int> current_frame_ids;
        for (const auto& det : tracked_detections) {
            current_frame_ids.insert(det.track_id);
        }

        // �ҳ���֡����ʧ��ID
        for (int id : active_ids) {
            if (current_frame_ids.find(id) == current_frame_ids.end()) {
                disappeared[id]++;
            }
        }

        //������ʧĿ��
        for (size_t j = 0; j < prev_detections.size(); j++) {
            if (!assigned_tracks[j]) {
                int track_id = prev_detections[j].track_id;
                // 检查是否超过帧数限制或时间限制
                bool exceed_frame_limit = disappeared[track_id] > max_frames_to_skip;
                bool exceed_time_limit = (current_time - track_timestamps[track_id]) > MAX_TRACK_LIFETIME_MS;
                
                if (exceed_frame_limit || exceed_time_limit) {
                    active_ids.erase(track_id);
                    crossed_center.erase(track_id);
                    last_x_pos.erase(track_id);
                    track_timestamps.erase(track_id);  // 清理时间戳记录
                }
            }
        }

        // 额外检查：清理所有超过时间限制的活跃ID
        std::vector<int> ids_to_remove;
        for (const auto& pair : track_timestamps) {
            if ((current_time - pair.second) > MAX_TRACK_LIFETIME_MS) {
                ids_to_remove.push_back(pair.first);
            }
        }
        
        for (int id : ids_to_remove) {
            active_ids.erase(id);
            crossed_center.erase(id);
            last_x_pos.erase(id);
            track_timestamps.erase(id);
            disappeared.erase(id);
        }

        // ������һ֡�ļ��
        prev_detections.clear();
        for (const auto& det : tracked_detections) {
            // 检查是否超过帧数限制或时间限制
            bool exceed_frame_limit = disappeared[det.track_id] <= max_frames_to_skip;
            bool within_time_limit = (current_time - track_timestamps[det.track_id]) <= MAX_TRACK_LIFETIME_MS;
            
            if (exceed_frame_limit && within_time_limit) {
                prev_detections.push_back(det);
            }
        }

        return tracked_detections;
    }

    // ��ȡÿ�����ļ���
    std::map<int, uint32_t> getCounts() const {
        return class_counts;
    }
    void setclasscount(std::vector<uint32_t> counters)
    {
        for (int i = 0; i < counters.size(); i++)
        {
            class_counts[i] = counters[i];
        }
    }
    // 对齐计数到指定值
    void alignCount(uint32_t target_count) {
        class_counts[0] = target_count;
    }
    // ��ȡ����λ��
    float getCenterLine() const {
        return center_line;
    }
    std::vector<CrossingRecord> getAndClearCrossingRecords() {
        std::vector<CrossingRecord> records = crossing_records;
        crossing_records.clear();
        return records;
    }
    bool hasCrossingRecords() const {
        return !crossing_records.empty();
    }
    // ����ͼ�����
    void setImageWidth(int width) {
        img_width = width;
    }
    void updateConfidenceThreshold(float new_threshold) {
        count_threshold = new_threshold;
    }
    // ���ø�����
    void reset() {
        next_id = 0;
        prev_detections.clear();
        class_counts.clear();
        disappeared.clear();
        counted_ids.clear();
        active_ids.clear();
        crossed_center.clear();
        last_x_pos.clear();
    }
};

class displayThread : public QThread
{
    Q_OBJECT // 这必须是第一行，这样才能使用Qt的元对象系统

public:
    displayThread(ResultQueue* resultQueue, int camera_id);
    void run() override;
    void drawDetections(cv::Mat& image, const std::vector<Detection>& detections, const std::vector<int>& padsize, uint32_t count1, uint32_t count2, uint32_t count3);
    void clearcount();
    cv::VideoWriter videoWriter;

signals:
    void resultReady(const QString& message, const string& strResult);
    void SendMat(Mat Res);
    void SendCount(std::vector<pair<int, uint32_t>>);
    void SendConfidence(record);
private:
    ResultQueue* resultQueue;
    int camera_id;
    bool m_stop = false;
    int count = 0;
    DisplayObjectTracker tracker1;  // 第一个追踪器，计数线位置55%
    DisplayObjectTracker tracker2;  // 第二个追踪器，计数线位置65%
    DisplayObjectTracker tracker3;  // 第三个追踪器，计数线位置75%
public slots:
    void onStop();
    void onStart();
    void countChange(int);
    void setcount(std::vector<uint32_t> t);
};
