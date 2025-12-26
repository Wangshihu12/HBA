#include <iostream>
#include <iomanip>
#include <fstream>
#include <string>

#include <mutex>
#include <assert.h>
#include <ros/ros.h>
#include <Eigen/StdVector>
#include <Eigen/Dense>
#include <sensor_msgs/Imu.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <sensor_msgs/PointCloud2.h>
#include <geometry_msgs/PoseArray.h>
#include <tf/transform_broadcaster.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl_conversions/pcl_conversions.h>

#include "ba.hpp"
#include "hba.hpp"
#include "tools.hpp"
#include "mypcl.hpp"

using namespace std;
using namespace Eigen;

int pcd_name_fill_num = 0;

void cut_voxel(unordered_map<VOXEL_LOC, OCTO_TREE_ROOT*>& feat_map,
                pcl::PointCloud<PointType>& feat_pt,
                Eigen::Quaterniond q, Eigen::Vector3d t, int fnum,
                double voxel_size, int window_size, float eigen_ratio)
{
    // 定义一个数组来存储体素的位置坐标（x, y, z）
    float loc_xyz[3];
    
    // 遍历所有的点云数据点
    for(PointType& p_c: feat_pt.points)
    {
        // 将点云的原始坐标转化为Eigen的三维向量
        Eigen::Vector3d pvec_orig(p_c.x, p_c.y, p_c.z);
        
        // 应用旋转（q）和平移（t）变换，得到转换后的坐标
        Eigen::Vector3d pvec_tran = q * pvec_orig + t;

        // 将转换后的坐标按照体素大小（voxel_size）进行归一化，计算体素的坐标
        // 归一化后，存储在`loc_xyz`数组中
        for(int j = 0; j < 3; j++)
        {
            loc_xyz[j] = pvec_tran[j] / voxel_size;
            // 如果坐标小于0，则将其减去1，保证坐标位于正确的体素范围
            if(loc_xyz[j] < 0) loc_xyz[j] -= 1.0;
        }

        // 根据归一化后的坐标创建一个体素位置（VOXEL_LOC）
        VOXEL_LOC position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);

        // 查找该位置是否已经在feat_map中存在对应的Octree根节点
        auto iter = feat_map.find(position);
        if(iter != feat_map.end())
        {
            // 如果存在，直接将原始坐标和变换后的坐标加入对应体素的记录
            iter->second->vec_orig[fnum].push_back(pvec_orig);  // 原始坐标加入vec_orig
            iter->second->vec_tran[fnum].push_back(pvec_tran);  // 变换后的坐标加入vec_tran

            // 将点的原始和变换后坐标分别加入对应的sig_orig和sig_tran队列中
            iter->second->sig_orig[fnum].push(pvec_orig);
            iter->second->sig_tran[fnum].push(pvec_tran);
        }
        else
        {
            // 如果该位置还没有对应的Octree根节点，创建一个新的Octree根节点
            OCTO_TREE_ROOT* ot = new OCTO_TREE_ROOT(window_size, eigen_ratio);

            // 将当前点的坐标添加到Octree的相应向量中
            ot->vec_orig[fnum].push_back(pvec_orig);
            ot->vec_tran[fnum].push_back(pvec_tran);
            ot->sig_orig[fnum].push(pvec_orig);
            ot->sig_tran[fnum].push(pvec_tran);

            // 计算该体素的中心点位置
            ot->voxel_center[0] = (0.5 + position.x) * voxel_size;
            ot->voxel_center[1] = (0.5 + position.y) * voxel_size;
            ot->voxel_center[2] = (0.5 + position.z) * voxel_size;

            // 计算体素的四分之一长度，用于Octree的分割
            ot->quater_length = voxel_size / 4.0;

            // 设置该Octree根节点的层级（一般从0开始）
            ot->layer = 0;

            // 将新的Octree根节点存入feat_map哈希表中，体素位置为key
            feat_map[position] = ot;
        }
    }
}

void parallel_comp(LAYER& layer, int thread_id, LAYER& next_layer)
{
    // 访问当前层的部分长度和层数
    int& part_length = layer.part_length;
    int& layer_num = layer.layer_num;

    // 每个线程负责处理的数据区间
    for (int i = thread_id * part_length; i < (thread_id + 1) * part_length; i++)
    {
        // 为当前处理的窗口创建两个点云数组（源点云和原始点云）
        vector<pcl::PointCloud<PointType>::Ptr> src_pc, raw_pc;
        src_pc.resize(WIN_SIZE);
        raw_pc.resize(WIN_SIZE);

        // 当前和前一轮的残差值
        double residual_cur = 0, residual_pre = 0;

        // 创建一个缓冲区，用于存储旋转矩阵和位移向量
        vector<IMUST> x_buf(WIN_SIZE);
        for (int j = 0; j < WIN_SIZE; j++)
        {
            // 将当前帧的旋转和位移存入缓冲区
            x_buf[j].R = layer.pose_vec[i * GAP + j].q.toRotationMatrix();
            x_buf[j].p = layer.pose_vec[i * GAP + j].t;
        }

        // 如果层数不为1，则为每个点云创建共享指针
        if (layer_num != 1)
            for (int j = i * GAP; j < i * GAP + WIN_SIZE; j++)
                src_pc[j - i * GAP] = (*layer.pcds[j]).makeShared();

        size_t mem_cost = 0; // 内存开销

        // 对每个窗口进行最大迭代次数的循环优化
        for (int loop = 0; loop < layer.max_iter; loop++)
        {
            // 如果当前层为1，加载新的点云数据
            if (layer_num == 1)
                for (int j = i * GAP; j < i * GAP + WIN_SIZE; j++)
                {
                    if (loop == 0)
                    {
                        // 在第一次迭代时加载PCD文件
                        pcl::PointCloud<PointType>::Ptr pc(new pcl::PointCloud<PointType>);
                        mypcl::loadPCD(layer.data_path, pcd_name_fill_num, pc, j, "pcd/");
                        raw_pc[j - i * GAP] = pc;
                    }
                    // 将原始点云存储到源点云数组
                    src_pc[j - i * GAP] = (*raw_pc[j - i * GAP]).makeShared();
                }

            // 创建一个空的体素映射
            unordered_map<VOXEL_LOC, OCTO_TREE_ROOT*> surf_map;

            // 对每个点云进行体素处理和切割
            for (size_t j = 0; j < WIN_SIZE; j++)
            {
                // 如果需要下采样，进行下采样处理
                if (layer.downsample_size > 0) downsample_voxel(*src_pc[j], layer.downsample_size);
                
                // 将下采样后的点云切割成体素，存储在体素映射中
                cut_voxel(surf_map, *src_pc[j], Eigen::Quaterniond(x_buf[j].R), x_buf[j].p,
                          j, layer.voxel_size, WIN_SIZE, layer.eigen_ratio);
            }

            // 对每个体素树进行切割处理
            for (auto iter = surf_map.begin(); iter != surf_map.end(); ++iter)
                iter->second->recut();

            // 创建一个VOX_HESS对象，用于存储体素优化过程中的信息
            VOX_HESS voxhess(WIN_SIZE);

            // 对每个体素进行优化
            for (auto iter = surf_map.begin(); iter != surf_map.end(); iter++)
                iter->second->tras_opt(voxhess);

            // 创建一个优化器对象，进行最小二乘法优化
            VOX_OPTIMIZER opt_lsv(WIN_SIZE);
            opt_lsv.remove_outlier(x_buf, voxhess, layer.reject_ratio);

            PLV(6) hess_vec;
            // 进行阻尼迭代
            opt_lsv.damping_iter(x_buf, voxhess, residual_cur, hess_vec, mem_cost);

            // 删除已处理的Octree节点
            for (auto iter = surf_map.begin(); iter != surf_map.end(); ++iter)
                delete iter->second;

            // 如果残差变化小于5%或者已经达到最大迭代次数，则退出迭代
            if (loop > 0 && abs(residual_pre - residual_cur) / abs(residual_cur) < 0.05 || loop == layer.max_iter - 1)
            {
                // 如果内存消耗更大，则更新该线程的内存消耗
                if (layer.mem_costs[thread_id] < mem_cost) layer.mem_costs[thread_id] = mem_cost;

                // 将计算得到的Hessian矩阵存储到当前层
                for (int j = 0; j < WIN_SIZE * (WIN_SIZE - 1) / 2; j++)
                    layer.hessians[i * (WIN_SIZE - 1) * WIN_SIZE / 2 + j] = hess_vec[j];

                break;
            }
            residual_pre = residual_cur;  // 更新残差值
        }

        // 为当前帧创建一个关键帧点云
        pcl::PointCloud<PointType>::Ptr pc_keyframe(new pcl::PointCloud<PointType>);
        for (size_t j = 0; j < WIN_SIZE; j++)
        {
            // 计算当前点云的变换矩阵
            Eigen::Quaterniond q_tmp;
            Eigen::Vector3d t_tmp;
            assign_qt(q_tmp, t_tmp, Quaterniond(x_buf[0].R.inverse() * x_buf[j].R),
                      x_buf[0].R.inverse() * (x_buf[j].p - x_buf[0].p));

            // 对当前点云进行变换
            pcl::PointCloud<PointType>::Ptr pc_oneframe(new pcl::PointCloud<PointType>);
            mypcl::transform_pointcloud(*src_pc[j], *pc_oneframe, t_tmp, q_tmp);

            // 将变换后的点云添加到关键帧点云中
            pc_keyframe = mypcl::append_cloud(pc_keyframe, *pc_oneframe);
        }

        // 对关键帧点云进行下采样处理
        downsample_voxel(*pc_keyframe, 0.05);

        // 将处理后的点云存储到下一个层级中
        next_layer.pcds[i] = pc_keyframe;
    }
}

void parallel_tail(LAYER& layer, int thread_id, LAYER& next_layer)
{
  // 引用当前层的部分长度、层号、剩余数据数量
  int& part_length = layer.part_length;
  int& layer_num = layer.layer_num;
  int& left_gap_num = layer.left_gap_num;

  // 定义时间统计变量，用于记录各个步骤的时间消耗
  double load_t = 0, undis_t = 0, dsp_t = 0, cut_t = 0, recut_t = 0, total_t = 0,
    tran_t = 0, sol_t = 0, save_t = 0;
  
  // 确保剩余数据数量的计算是否正确
  if(layer.gap_num-(layer.thread_num-1)*part_length+1 != left_gap_num) 
    printf("THIS IS WRONG!\n");

  // 每个线程处理的区间：根据线程 ID 计算处理的区间范围
  for (uint i = thread_id * part_length; i < thread_id * part_length + left_gap_num; i++)
  {
    printf("parallel computing %d\n", i);
    double t0, t1;
    double t_begin = ros::Time::now().toSec();  // 记录开始时间
    
    // 初始化源点云和原始点云数组
    vector<pcl::PointCloud<PointType>::Ptr> src_pc, raw_pc;
    src_pc.resize(WIN_SIZE); raw_pc.resize(WIN_SIZE);
    
    // 当前和前一轮的残差值
    double residual_cur = 0, residual_pre = 0;
    vector<IMUST> x_buf(WIN_SIZE);  // 存储旋转矩阵和位移向量
    
    // 初始化缓冲区，将位姿从 pose_vec 中提取出来
    for (int j = 0; j < WIN_SIZE; j++)
    {
      x_buf[j].R = layer.pose_vec[i * GAP + j].q.toRotationMatrix();
      x_buf[j].p = layer.pose_vec[i * GAP + j].t;
    }
    
    // 如果当前层不是最顶层，加载已有的点云数据
    if (layer_num != 1)
    {
      t0 = ros::Time::now().toSec();  // 记录时间
      for (int j = i * GAP; j < i * GAP + WIN_SIZE; j++)
        src_pc[j - i * GAP] = (*layer.pcds[j]).makeShared();  // 加载点云
      load_t += ros::Time::now().toSec() - t0;  // 累加加载时间
    }

    size_t mem_cost = 0;  // 内存开销初始化
    // 最大迭代次数循环
    for (int loop = 0; loop < layer.max_iter; loop++)
    {
      // 如果当前层是最顶层，加载新的点云数据
      if (layer_num == 1)
      {
        t0 = ros::Time::now().toSec();  // 记录时间
        for (int j = i * GAP; j < i * GAP + WIN_SIZE; j++)
        {
          if (loop == 0)
          {
            pcl::PointCloud<PointType>::Ptr pc(new pcl::PointCloud<PointType>);
            mypcl::loadPCD(layer.data_path, pcd_name_fill_num, pc, j, "pcd/");
            raw_pc[j - i * GAP] = pc;
          }
          src_pc[j - i * GAP] = (*raw_pc[j - i * GAP]).makeShared();
        }
        load_t += ros::Time::now().toSec() - t0;  // 累加加载时间
      }

      unordered_map<VOXEL_LOC, OCTO_TREE_ROOT*> surf_map;  // 存储体素映射

      // 对每个点云进行体素下采样和切割
      for (size_t j = 0; j < WIN_SIZE; j++)
      {
        t0 = ros::Time::now().toSec();  // 记录下采样时间
        if (layer.downsample_size > 0) 
          downsample_voxel(*src_pc[j], layer.downsample_size);  // 下采样
        dsp_t += ros::Time::now().toSec() - t0;  // 累加下采样时间

        t0 = ros::Time::now().toSec();  // 记录切割时间
        cut_voxel(surf_map, *src_pc[j], Quaterniond(x_buf[j].R), x_buf[j].p,
                  j, layer.voxel_size, WIN_SIZE, layer.eigen_ratio);  // 切割体素
        cut_t += ros::Time::now().toSec() - t0;  // 累加切割时间
      }

      t0 = ros::Time::now().toSec();  // 记录重切割时间
      for (auto iter = surf_map.begin(); iter != surf_map.end(); ++iter)
        iter->second->recut();  // 重切割操作
      recut_t += ros::Time::now().toSec() - t0;  // 累加重切割时间

      t0 = ros::Time::now().toSec();  // 记录变换时间
      VOX_HESS voxhess(WIN_SIZE);  // Hessian 矩阵初始化
      for (auto iter = surf_map.begin(); iter != surf_map.end(); iter++)
        iter->second->tras_opt(voxhess);  // 变换操作
      tran_t += ros::Time::now().toSec() - t0;  // 累加变换时间

      // 进行优化操作
      VOX_OPTIMIZER opt_lsv(WIN_SIZE);
      t0 = ros::Time::now().toSec();  // 记录求解时间
      opt_lsv.remove_outlier(x_buf, voxhess, layer.reject_ratio);  // 去除异常值
      PLV(6) hess_vec;
      opt_lsv.damping_iter(x_buf, voxhess, residual_cur, hess_vec, mem_cost);  // 阻尼迭代
      sol_t += ros::Time::now().toSec() - t0;  // 累加求解时间

      // 清理体素映射
      for (auto iter = surf_map.begin(); iter != surf_map.end(); ++iter)
        delete iter->second;
            
      // 如果残差收敛或达到最大迭代次数，则终止迭代
      if (loop > 0 && abs(residual_pre - residual_cur) / abs(residual_cur) < 0.05 || loop == layer.max_iter - 1)
      {
        if (layer.mem_costs[thread_id] < mem_cost) 
          layer.mem_costs[thread_id] = mem_cost;  // 更新内存消耗

        if (i < thread_id * part_length + left_gap_num)
          for (int j = 0; j < WIN_SIZE * (WIN_SIZE - 1) / 2; j++)
            layer.hessians[i * (WIN_SIZE - 1) * WIN_SIZE / 2 + j] = hess_vec[j];  // 存储 Hessian 矩阵

        break;  // 退出迭代
      }
      residual_pre = residual_cur;  // 更新残差
    }
    
    // 计算并存储关键帧点云
    pcl::PointCloud<PointType>::Ptr pc_keyframe(new pcl::PointCloud<PointType>);
    for (size_t j = 0; j < WIN_SIZE; j++)
    {
      t1 = ros::Time::now().toSec();  // 记录时间
      Eigen::Quaterniond q_tmp;
      Eigen::Vector3d t_tmp;
      assign_qt(q_tmp, t_tmp, Quaterniond(x_buf[0].R.inverse() * x_buf[j].R),
                x_buf[0].R.inverse() * (x_buf[j].p - x_buf[0].p));  // 计算变换矩阵

      pcl::PointCloud<PointType>::Ptr pc_oneframe(new pcl::PointCloud<PointType>);
      mypcl::transform_pointcloud(*src_pc[j], *pc_oneframe, t_tmp, q_tmp);  // 对点云进行变换
      pc_keyframe = mypcl::append_cloud(pc_keyframe, *pc_oneframe);  // 将变换后的点云追加到关键帧
      save_t += ros::Time::now().toSec() - t1;  // 累加保存时间
    }

    t0 = ros::Time::now().toSec();  // 记录下采样时间
    downsample_voxel(*pc_keyframe, 0.05);  // 对关键帧点云下采样
    dsp_t += ros::Time::now().toSec() - t0;  // 累加下采样时间

    t0 = ros::Time::now().toSec();  // 记录保存时间
    next_layer.pcds[i] = pc_keyframe;  // 将关键帧点云保存到下一个层
    save_t += ros::Time::now().toSec() - t0;  // 累加保存时间
    
    total_t += ros::Time::now().toSec() - t_begin;  // 累加总时间
  }

  // 处理尾部数据（如果有剩余数据）
  if (layer.tail > 0)
  {
    int i = thread_id * part_length + left_gap_num;  // 计算尾部数据的起始位置

    vector<pcl::PointCloud<PointType>::Ptr> src_pc, raw_pc;
    src_pc.resize(layer.last_win_size); raw_pc.resize(layer.last_win_size);

    double residual_cur = 0, residual_pre = 0;
    vector<IMUST> x_buf(layer.last_win_size);
    
    for (int j = 0; j < layer.last_win_size; j++)
    {
      x_buf[j].R = layer.pose_vec[i * GAP + j].q.toRotationMatrix();
      x_buf[j].p = layer.pose_vec[i * GAP + j].t;
    }

    if (layer_num != 1)
    {
      for (int j = i * GAP; j < i * GAP + layer.last_win_size; j++)
        src_pc[j - i * GAP] = (*layer.pcds[j]).makeShared();
    }

    size_t mem_cost = 0;
    for (int loop = 0; loop < layer.max_iter; loop++)
    {
      if (layer_num == 1)
        for (int j = i * GAP; j < i * GAP + layer.last_win_size; j++)
        {
          if (loop == 0)
          {
            pcl::PointCloud<PointType>::Ptr pc(new pcl::PointCloud<PointType>);
            mypcl::loadPCD(layer.data_path, pcd_name_fill_num, pc, j, "pcd/");
            raw_pc[j - i * GAP] = pc;
          }
          src_pc[j - i * GAP] = (*raw_pc[j - i * GAP]).makeShared();          
        }

      unordered_map<VOXEL_LOC, OCTO_TREE_ROOT*> surf_map;

      for (size_t j = 0; j < layer.last_win_size; j++)
      {
        if (layer.downsample_size > 0) 
          downsample_voxel(*src_pc[j], layer.downsample_size);
        cut_voxel(surf_map, *src_pc[j], Quaterniond(x_buf[j].R), x_buf[j].p,
                  j, layer.voxel_size, layer.last_win_size, layer.eigen_ratio);
      }
      for (auto iter = surf_map.begin(); iter != surf_map.end(); ++iter)
        iter->second->recut();
      
      VOX_HESS voxhess(layer.last_win_size);
      for (auto iter = surf_map.begin(); iter != surf_map.end(); iter++)
        iter->second->tras_opt(voxhess);

      VOX_OPTIMIZER opt_lsv(layer.last_win_size);
      opt_lsv.remove_outlier(x_buf, voxhess, layer.reject_ratio);
      PLV(6) hess_vec;
      opt_lsv.damping_iter(x_buf, voxhess, residual_cur, hess_vec, mem_cost);

      for (auto iter = surf_map.begin(); iter != surf_map.end(); ++iter)
        delete iter->second;
      
      if (loop > 0 && abs(residual_pre - residual_cur) / abs(residual_cur) < 0.05 || loop == layer.max_iter - 1)
      {
        if (layer.mem_costs[thread_id] < mem_cost) 
          layer.mem_costs[thread_id] = mem_cost;

        for (int j = 0; j < layer.last_win_size * (layer.last_win_size - 1) / 2; j++)
          layer.hessians[i * (WIN_SIZE - 1) * WIN_SIZE / 2 + j] = hess_vec[j];
        
        break;
      }
      residual_pre = residual_cur;
    }

    pcl::PointCloud<PointType>::Ptr pc_keyframe(new pcl::PointCloud<PointType>);
    for (size_t j = 0; j < layer.last_win_size; j++)
    {
      Eigen::Quaterniond q_tmp;
      Eigen::Vector3d t_tmp;
      assign_qt(q_tmp, t_tmp, Quaterniond(x_buf[0].R.inverse() * x_buf[j].R),
                x_buf[0].R.inverse() * (x_buf[j].p - x_buf[0].p));

      pcl::PointCloud<PointType>::Ptr pc_oneframe(new pcl::PointCloud<PointType>);
      mypcl::transform_pointcloud(*src_pc[j], *pc_oneframe, t_tmp, q_tmp);
      pc_keyframe = mypcl::append_cloud(pc_keyframe, *pc_oneframe);
    }
    downsample_voxel(*pc_keyframe, 0.05);
    next_layer.pcds[i] = pc_keyframe;
  }

  // 打印每个步骤的时间统计信息
  printf("total time: %.2fs\n", total_t);
  printf("load pcd %.2fs %.2f%% | undistort pcd %.2fs %.2f%% | "
   "downsample %.2fs %.2f%% | cut voxel %.2fs %.2f%% | recut %.2fs %.2f%% | trans %.2fs %.2f%% | solve %.2fs %.2f%% | "
   "save pcd %.2fs %.2f%%\n",
    load_t, load_t / total_t * 100, undis_t, undis_t / total_t * 100,
    dsp_t, dsp_t / total_t * 100, cut_t, cut_t / total_t * 100, recut_t, recut_t / total_t * 100, tran_t, tran_t / total_t * 100,
    sol_t, sol_t / total_t * 100, save_t, save_t / total_t * 100);
}

void global_ba(LAYER& layer)
{
  int window_size = layer.pose_vec.size();  // 获取当前窗口大小，窗口大小即当前层中的位姿数量
  vector<IMUST> x_buf(window_size);  // 创建一个用于存储位姿信息的缓冲区

  // 将位姿信息从 pose_vec 转换到旋转矩阵（R）和位移向量（p）
  for(int i = 0; i < window_size; i++)
  {
    x_buf[i].R = layer.pose_vec[i].q.toRotationMatrix();  // 将四元数转换为旋转矩阵
    x_buf[i].p = layer.pose_vec[i].t;  // 获取位移向量
  }

  // 初始化点云数组
  vector<pcl::PointCloud<PointType>::Ptr> src_pc;
  src_pc.resize(window_size);
  // 加载点云数据
  for(int i = 0; i < window_size; i++)
    src_pc[i] = (*layer.pcds[i]).makeShared();

  double residual_cur = 0, residual_pre = 0;  // 当前和前一轮的残差
  size_t mem_cost = 0, max_mem = 0;  // 内存消耗和最大内存消耗
  double dsp_t = 0, cut_t = 0, recut_t = 0, tran_t = 0, sol_t = 0, t0;  // 各步骤时间统计

  // 开始迭代优化过程
  for(int loop = 0; loop < layer.max_iter; loop++)  // 最大迭代次数
  {
    std::cout << "---------------------" << std::endl;
    std::cout << "Iteration " << loop << std::endl;  // 打印当前迭代次数

    unordered_map<VOXEL_LOC, OCTO_TREE_ROOT*> surf_map;  // 用于存储体素信息的映射表

    // 对每个窗口中的点云进行下采样和体素切割
    for(int i = 0; i < window_size; i++)
    {
      t0 = ros::Time::now().toSec();  // 记录下采样开始时间
      if(layer.downsample_size > 0) 
        downsample_voxel(*src_pc[i], layer.downsample_size);  // 进行体素下采样
      dsp_t += ros::Time::now().toSec() - t0;  // 累加下采样时间

      t0 = ros::Time::now().toSec();  // 记录切割开始时间
      cut_voxel(surf_map, *src_pc[i], Quaterniond(x_buf[i].R), x_buf[i].p, i,
                layer.voxel_size, window_size, layer.eigen_ratio*2);  // 进行体素切割
      cut_t += ros::Time::now().toSec() - t0;  // 累加切割时间
    }

    t0 = ros::Time::now().toSec();  // 记录重切割时间
    for(auto iter = surf_map.begin(); iter != surf_map.end(); ++iter)
      iter->second->recut();  // 重切割操作
    recut_t += ros::Time::now().toSec() - t0;  // 累加重切割时间

    t0 = ros::Time::now().toSec();  // 记录变换时间
    VOX_HESS voxhess(window_size);  // 初始化Hessian矩阵
    for(auto iter = surf_map.begin(); iter != surf_map.end(); ++iter)
      iter->second->tras_opt(voxhess);  // 进行变换优化
    tran_t += ros::Time::now().toSec() - t0;  // 累加变换时间

    t0 = ros::Time::now().toSec();  // 记录求解时间
    VOX_OPTIMIZER opt_lsv(window_size);  // 优化器初始化
    opt_lsv.remove_outlier(x_buf, voxhess, layer.reject_ratio);  // 去除异常值
    PLV(6) hess_vec;  // Hessian矩阵
    opt_lsv.damping_iter(x_buf, voxhess, residual_cur, hess_vec, mem_cost);  // 进行阻尼迭代
    sol_t += ros::Time::now().toSec() - t0;  // 累加求解时间

    // 清理体素映射
    for(auto iter = surf_map.begin(); iter != surf_map.end(); ++iter)
      delete iter->second;

    // 输出当前残差信息
    cout << "Residual absolute: " << abs(residual_pre - residual_cur) << " | "
         << "percentage: " << abs(residual_pre - residual_cur) / abs(residual_cur) << endl;

    // 判断是否收敛：如果残差的相对变化小于5%或者已达到最大迭代次数
    if(loop > 0 && abs(residual_pre - residual_cur) / abs(residual_cur) < 0.05 || loop == layer.max_iter - 1)
    {
      // 记录最大内存消耗
      if(max_mem < mem_cost) 
        max_mem = mem_cost;

      // 根据宏定义决定是否保存 Hessian 矩阵
      #ifdef FULL_HESS
      for(int i = 0; i < window_size * (window_size - 1) / 2; i++)
        layer.hessians[i] = hess_vec[i];  // 存储完整的 Hessian 矩阵
      #else
      // 如果没有 FULL_HESS，则存储一部分 Hessian 矩阵
      for(int i = 0; i < window_size - 1; i++)
      {
        Matrix6d hess = Hess_cur.block(6 * i, 6 * i + 6, 6, 6);
        for(int row = 0; row < 6; row++)
          for(int col = 0; col < 6; col++)
            hessFile << hess(row, col) << ((row * col == 25) ? "" : " ");  // 存储 Hessian 元素
        if(i < window_size - 2) 
          hessFile << "\n";  // 换行
      }
      #endif

      break;  // 如果收敛，则跳出循环
    }

    residual_pre = residual_cur;  // 更新前一轮残差
  }

  // 更新优化后的位姿信息
  for(int i = 0; i < window_size; i++)
  {
    layer.pose_vec[i].q = Quaterniond(x_buf[i].R);  // 更新四元数
    layer.pose_vec[i].t = x_buf[i].p;  // 更新位移向量
  }

  // 打印每个步骤的时间消耗
  printf("Downsample: %f, Cut: %f, Recut: %f, Tras: %f, Sol: %f\n", dsp_t, cut_t, recut_t, tran_t, sol_t);
}

void distribute_thread(LAYER& layer, LAYER& next_layer)
{
  int& thread_num = layer.thread_num;
  double t0 = ros::Time::now().toSec();
  for(int i = 0; i < thread_num; i++)
    if(i < thread_num-1)
      layer.mthreads[i] = new thread(parallel_comp, ref(layer), i, ref(next_layer));
    else
      layer.mthreads[i] = new thread(parallel_tail, ref(layer), i, ref(next_layer));
  // printf("Thread distribution time: %f\n", ros::Time::now().toSec()-t0);

  t0 = ros::Time::now().toSec();
  for(int i = 0; i < thread_num; i++)
  {
    layer.mthreads[i]->join();
    delete layer.mthreads[i];
  }
  // printf("Thread join time: %f\n", ros::Time::now().toSec()-t0);
}

int main(int argc, char** argv)
{
	ros::init(argc, argv, "hba");
	ros::NodeHandle nh("~");

  int total_layer_num, thread_num;
  string data_path;

  nh.getParam("total_layer_num", total_layer_num);
  nh.getParam("pcd_name_fill_num", pcd_name_fill_num);
  nh.getParam("data_path", data_path);
  nh.getParam("thread_num", thread_num);

  HBA hba(total_layer_num, data_path, thread_num);
  for(int i = 0; i < total_layer_num-1; i++)
  {
    std::cout<<"---------------------"<<std::endl;
    distribute_thread(hba.layers[i], hba.layers[i+1]);
    hba.update_next_layer_state(i);
  }
  global_ba(hba.layers[total_layer_num-1]);
  hba.pose_graph_optimization();
  printf("iteration complete\n");
}