#pragma once
#include <vector>
#include <QMutex>
#include <QWaitCondition>
#include <opencv2/opencv.hpp>
#include <QDebug>
#include <windows.h>

#include <opencv2/opencv.hpp>
using namespace std;
using namespace cv;
struct CrossingRecord {
    int track_id;       // Ŀ��ĸ���ID
    int class_id;       // Ŀ������ID
    float confidence;   // ��������ʱ�����Ŷ�
};
struct Detection {
    float x;          // ���ĵ�x���꣨��һ����
    float y;          // ���ĵ�y���꣨��һ����
    float w;          // ���ȣ���һ����
    float h;          // �߶ȣ���һ����
    float angle;      // ��ת�Ƕȣ����ȣ�
    float confidence; // ���Ŷ�
    int class_id;     // ���ID
    int track_id;     // ����ID
    double timestamp; // 时间戳（毫秒）
};
struct record {
    int object_id;
    QString id_class;
    float object_id_confidence;
};

struct InputQueue
{
    queue<Mat> inputqueue;  // ʹ�ö��д洢���
    QMutex mtx;  // ������
    QWaitCondition cv;  // ���������������߳�ͬ��
};

struct Result {
    std::vector<Detection> nms_results;
    cv::Mat ResPic;
    std::vector<int> padsize;  // 添加padsize信息：[h, w, y, x]
    int camera_id = 1;  // 相机ID，默认为1（第一个相机），2表示第二个相机
};

struct ResultQueue {
    queue<Result> resultsQueue;  // ʹ�ö��д洢���
    queue<record> records;
    QMutex mtx;  // ������
    QWaitCondition cv;  // ���������������߳�ͬ��
};
