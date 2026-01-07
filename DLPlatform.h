#pragma once
#define _CRT_SECURE_NO_WARNINGS
#include <QtWidgets/QMainWindow>
#include "ui_DLPlatform.h"
#include <QProcess>
#include <fstream>
#include <vector>
#include <QThreadPool>
#include "struct.h"
#include <DisplayThread.h>
#include "MvCameraControl.h"
#include <QDateTime>
#include <QMessageBox>
#include <UsersLogin.h>
#include <Detail.h>
#include "TensorRTThread.h"
class DLPlatform : public QMainWindow
{
    Q_OBJECT

public:
    DLPlatform(QWidget *parent = nullptr);
    void updateUITextChinese();
    void updateUITextEnglish();
    ~DLPlatform();
    QThreadPool* threadPool;
    QString m_pythonInterpreterPath;
    //工控机
    QString m_pythonScriptPath = "D:\\DLPlatForm\\model.py";
    QString autoLabelScript = "D:\\DLPlatform\\Autolabel.py";
    QString MyModelListPath = "D:\\DLPlatform\\SaveEngine\\";
    QString exportScript = "D:\\DLPlatform\\ExportModel.py";
    QString TensorScript = "trtexec";
    uint32_t lastcount;

    bool chinesemode = true;
    //本机
    //QString m_pythonScriptPath = "F:\\DLPlatform\\DLPlatform\\DLPlatform\\model.py";
    //QString autoLabelScript = "F:\\DLPlatform\\DLPlatform\\DLPlatform\\Autolabel.py";
    //QString MyModelListPath = "F:\\DLPlatform\\DLPlatform\\DLPlatform\\SaveEngine\\";
    //QString exportScript = "F:\\DLPlatform\\DLPlatform\\DLPlatform\\ExportModel.py";
    //QString TensorScript = "trtexec";
    QTimer* timer;


    QString m_datasetPath;
    QString m_modelPath;
    QString m_trainPath;
    QString m_imagePath;
    QString inputpath;
    InputQueue inputQueue;
    ResultQueue resultQueue;
    ResultQueue resultQueue2;  // 第二个相机的结果队列
    QString classespath;
    QThread* displayTread;
    QThread* displayTread2;  // 第二个相机的显示线程
    QString m_classPath="D:\\DLPlatform\\SaveEngine\\classes.txt";
    QStringList m_detectedClasses; // 存储检测到的类别
    float Confidence=0.5;
    void* mvhandle = NULL;  // 第一个相机句柄
    void* mvhandle2 = NULL; // 第二个相机句柄
    int runmode;
    InputQueue inputQueue2;  // 第二个相机的输入队列

    void writeLogFile(const QDateTime& startTime, const QDateTime& endTime, int camera1Count, int camera2Count);  // 写入日志文件函数
private slots:
    void Changelanguage();
    void runInference();
    void onTimeout();
 

private:
    Ui::DLPlatformClass ui;
    QProcess* m_process;
    // 用于视频生成的变量
    bool m_collectFrames = false;
    cv::VideoWriter m_videoWriter;
    QString m_videoFilePath;
    int m_frameSkipCounter;
    QDateTime m_videoStartTime;
    int m_frameCount = 0;
    
    // 时间记录变量
    QDateTime m_startTime;
    QDateTime m_endTime;
    
private:
    TensorRTThread* tensorrtThread1;
    TensorRTThread* tensorrtThread2;  // 第二个相机的运行线程

signals:
    void SendMatSignal(cv::Mat image);
    void SendMatSignal2(cv::Mat image);  // 第二个相机的信号
    void setfistcount(std::vector<uint32_t>);
    void setsecondcount(std::vector<uint32_t>);
    void checkClick(QStringList contexts);
};

