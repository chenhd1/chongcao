#ifndef OBJECTTRACKER_H
#define OBJECTTRACKER_H

#include <vector>
#include <memory>
#include <opencv2/opencv.hpp>
#include "struct.h"

// 跟踪状态枚举
enum class TrackState {
    New = 0,
    Tracked = 1,
    Lost = 2,
    Removed = 3
};

// 跟踪对象类
class TrackedObject {
public:
    TrackedObject(const Detection& detection, int track_id);
    
    // 更新跟踪对象
    void update(const Detection& detection);
    
    // 预测下一帧位置
    void predict();
    
    // 获取当前状态
    TrackState getState() const { return m_state; }
    int getTrackId() const { return m_trackId; }
    int getAge() const { return m_age; }
    int getHitStreak() const { return m_hitStreak; }
    int getTimeSinceUpdate() const { return m_timeSinceUpdate; }
    
    // 获取当前检测框
    Detection getCurrentDetection() const { return m_currentDetection; }
    
    // 设置状态
    void setState(TrackState state) { m_state = state; }
    
    // 增加年龄
    void incrementAge() { m_age++; m_timeSinceUpdate++; }
    
    // 标记为命中
    void markHit() { m_hitStreak++; m_timeSinceUpdate = 0; }
    
private:
    int m_trackId;
    Detection m_currentDetection;
    Detection m_predictedDetection;
    TrackState m_state;
    int m_age;
    int m_hitStreak;
    int m_timeSinceUpdate;
    
    // 卡尔曼滤波器相关（简化版）
    cv::Point2f m_velocity;
    cv::Point2f m_position;
};

// 对象跟踪器类
class ObjectTracker {
public:
    ObjectTracker(int max_age = 30, int min_hits = 3, float iou_threshold = 0.3);
    ~ObjectTracker();
    
    // 更新跟踪器
    std::vector<TrackedObject> update(const std::vector<Detection>& detections);
    
    // 获取当前活跃的跟踪对象
    std::vector<TrackedObject> getActiveTracks() const;
    
    // 获取跟踪统计信息
    int getTotalTrackCount() const { return m_nextTrackId - 1; }
    int getActiveTrackCount() const;
    
    // 重置跟踪器
    void reset();
    
    // 设置参数
    void setMaxAge(int max_age) { m_maxAge = max_age; }
    void setMinHits(int min_hits) { m_minHits = min_hits; }
    void setIouThreshold(float threshold) { m_iouThreshold = threshold; }
    
private:
    // 计算旋转IoU
    float calculateRotatedIoU(const Detection& det1, const Detection& det2);
    
    // 数据关联
    void associateDetectionsToTracks(const std::vector<Detection>& detections,
                                   std::vector<std::pair<int, int>>& matches,
                                   std::vector<int>& unmatched_detections,
                                   std::vector<int>& unmatched_tracks);
    
    // 创建新的跟踪对象
    void createNewTracks(const std::vector<Detection>& detections,
                        const std::vector<int>& unmatched_detections);
    
    // 更新匹配的跟踪对象
    void updateMatchedTracks(const std::vector<Detection>& detections,
                           const std::vector<std::pair<int, int>>& matches);
    
    // 处理未匹配的跟踪对象
    void handleUnmatchedTracks(const std::vector<int>& unmatched_tracks);
    
    // 移除死亡的跟踪对象
    void removeDeadTracks();
    
private:
    std::vector<std::unique_ptr<TrackedObject>> m_tracks;
    int m_nextTrackId;
    int m_maxAge;        // 最大年龄
    int m_minHits;       // 最小命中次数
    float m_iouThreshold; // IoU阈值
    
    // 统计信息
    int m_frameCount;
};

#endif // OBJECTTRACKER_H