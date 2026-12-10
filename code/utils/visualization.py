"""
Visualization utilities for data selection and analysis
This module provides functions for visualizing task overlap and other statistics
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import logging


logger = logging.getLogger(__name__)
handler = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)
logger.setLevel(logging.INFO)

# def save_task_overlap_matrix(overlap_matrix, task_names, output_path, filename_base):
#     """

    





    


#     """
#     os.makedirs(output_path, exist_ok=True)
    

#     file_path = os.path.join(output_path, f"{filename_base}_overlap_matrix.xlsx")
#     with pd.ExcelWriter(file_path, engine='openpyxl') as writer:

#         task_counts = overlap_matrix["task_counts"]
#         counts_df = pd.DataFrame({
#             'Task': list(task_counts.keys()),
#             'Sample Count': list(task_counts.values())
#         })
#         counts_df.to_excel(writer, sheet_name='Task Counts', index=False)
        

#         overlap_count = overlap_matrix["overlap_count"]
#         count_matrix = []
#         for task1 in task_names:
#             row = [overlap_count[task1].get(task2, 0) for task2 in task_names]
#             count_matrix.append(row)
        
#         count_df = pd.DataFrame(count_matrix, 
#                                index=task_names,
#                                columns=task_names)
#         count_df.to_excel(writer, sheet_name='Overlap Count')
        

#         overlap_ratio = overlap_matrix["overlap_ratio"]
#         ratio_matrix = []
#         for task1 in task_names:
#             row = [overlap_ratio[task1].get(task2, 0) for task2 in task_names]
#             ratio_matrix.append(row)
        
#         ratio_df = pd.DataFrame(ratio_matrix,
#                                index=task_names,
#                                columns=task_names)
        

#         ratio_df_pct = ratio_df.map(lambda x: f"{x*100:.1f}%")
#         ratio_df_pct.to_excel(writer, sheet_name='Overlap Percentage')
        

#         ratio_df.to_excel(writer, sheet_name='Overlap Ratio Raw')
    

#     return file_path

# def save_task_overlap_heatmap(overlap_matrix, task_names, output_path, filename_base):
#     """
#     Save task overlap matrix as heatmap
    
#     Parameters:
#         overlap_matrix: dict, dictionary containing overlap matrix info including overlap_count, overlap_ratio and task_counts
#         task_names: list, list of task names
#         output_path: str, output path
#         filename_base: str, base part of filename
    
#     Returns:
#         str: path to saved heatmap file
#     """
#     os.makedirs(output_path, exist_ok=True)
    
#     # Prepare data
#     overlap_ratio = overlap_matrix["overlap_ratio"]
#     ratio_matrix = []
#     for task1 in task_names:
#         row = [overlap_ratio[task1].get(task2, 0) for task2 in task_names]
#         ratio_matrix.append(row)
    
#     # Create DataFrame
#     ratio_df = pd.DataFrame(ratio_matrix, index=task_names, columns=task_names)
    
#     # Set figure size
#     plt.figure(figsize=(10, 8))
    
#     # Create heatmap with English labels
#     sns.heatmap(ratio_df, annot=True, cmap="YlGnBu", fmt=".2f", linewidths=.5, cbar_kws={"label": "Overlap Ratio"})
    
#     plt.title("Task Data Overlap Ratio")
#     plt.tight_layout()
    
#     # Save image
#     file_path = os.path.join(output_path, f"{filename_base}_overlap_heatmap.png")
#     plt.savefig(file_path, dpi=300, bbox_inches='tight')
#     plt.close()
    
#     logger.info("Task overlap heatmap saved to: %s", file_path)
#     return file_path

# def display_task_overlap_matrix(overlap_matrix, task_names):
#     """

    



#     """

    


#     for task, count in overlap_matrix["task_counts"].items():
#         print(f"{task}: {count}")
    



#     header = "Task".ljust(15)
#     for task in task_names:
#         header += task.ljust(12)
#     print(header)
    

#     for task1 in task_names:
#         row = task1.ljust(15)
#         for task2 in task_names:
#             overlap = overlap_matrix["overlap_count"][task1][task2]
#             row += str(overlap).ljust(12)
#         print(row)
    



#     header = "Task".ljust(15)
#     for task in task_names:
#         header += task.ljust(12)
#     print(header)
    

#     for task1 in task_names:
#         row = task1.ljust(15)
#         for task2 in task_names:
#             overlap_pct = overlap_matrix["overlap_ratio"][task1][task2] * 100
#             row += f"{overlap_pct:.1f}%".ljust(12)
#         print(row)

def visualize_embedding(embedding_result, task_labels, output_path, ckpt_info, n_components=2, color_scheme='distinct', point_size=30, opacity=0.7, interactive=None, method_name='t-SNE'):
    """Implementation helper."""
    unique_tasks = np.unique(task_labels)
    n_tasks = len(unique_tasks)
    
    
    
    if interactive is None:
        interactive = (n_tasks > 15)
    
    
    df = pd.DataFrame()
    df['x'] = embedding_result[:, 0]
    df['y'] = embedding_result[:, 1]
    if n_components == 3:
        df['z'] = embedding_result[:, 2]
    df['task'] = task_labels
    
    
    os.makedirs(output_path, exist_ok=True)
    
    
    if color_scheme == 'default':
        palette = sns.color_palette("husl", n_tasks)
    elif color_scheme == 'distinct':
        
        palette = generate_distinct_colors(n_tasks)
    elif color_scheme == 'tableau':
        palette = sns.color_palette("tab20", n_tasks)
    elif color_scheme == 'colorblind':
        palette = sns.color_palette("colorblind", min(n_tasks, 10))
        if n_tasks > 10:
            
            add_colors = [(c[0]*0.8, c[1]*0.8, c[2]*0.8) for c in palette[:n_tasks-10]]
            palette = list(palette) + add_colors
    else:
        palette = sns.color_palette("husl", n_tasks)
    
    
    if isinstance(ckpt_info, list):
        if len(ckpt_info) == 1:
            file_suffix = f'ckpt{ckpt_info[0]}'
        else:
            file_suffix = 'multi_ckpt'
    else:
        file_suffix = f'ckpt{ckpt_info}'
    
    
    method_lowercase = method_name.lower().replace('-', '')  
    
    
    if n_components == 2:
        plt.figure(figsize=(14, 12))
        scatter = sns.scatterplot(
            x='x', y='y', 
            hue='task', 
            data=df, 
            palette=palette, 
            alpha=opacity, 
            s=point_size,
            edgecolor='w',
            linewidth=0.5
        )
        
        
        if isinstance(ckpt_info, list) and len(ckpt_info) > 1:
            plt.title(f'{method_name} Visualization of Task Gradients (Multiple Checkpoints)')
        else:
            plt.title(f'{method_name} Visualization of Task Gradients (Checkpoint {ckpt_info})')
        
        plt.xlabel(f'{method_name} Component 1')
        plt.ylabel(f'{method_name} Component 2')
        
        
        if n_tasks > 10:  
            ncol = max(1, n_tasks // 15)  
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small', ncol=ncol)
        else:
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, f'{method_lowercase}_2d_{file_suffix}.png'), dpi=300)
        
        
        plt.legend([],[], frameon=False)
        plt.savefig(os.path.join(output_path, f'{method_lowercase}_2d_{file_suffix}_no_legend.png'), dpi=300)
        plt.close()
    else:  # 3D
        from mpl_toolkits.mplot3d import Axes3D
        fig = plt.figure(figsize=(14, 12))
        ax = fig.add_subplot(111, projection='3d')
        
        for i, task in enumerate(unique_tasks):
            task_data = df[df['task'] == task]
            ax.scatter(
                task_data['x'], 
                task_data['y'], 
                task_data['z'], 
                label=task, 
                color=palette[i], 
                alpha=opacity, 
                s=point_size,
                edgecolors='w',
                linewidth=0.5
            )
        
        
        if isinstance(ckpt_info, list) and len(ckpt_info) > 1:
            ax.set_title(f'{method_name} 3D Visualization of Task Gradients (Multiple Checkpoints)')
        else:
            ax.set_title(f'{method_name} 3D Visualization of Task Gradients (Checkpoint {ckpt_info})')
            
        ax.set_xlabel(f'{method_name} Component 1')
        ax.set_ylabel(f'{method_name} Component 2')
        ax.set_zlabel(f'{method_name} Component 3')
        
        
        if n_tasks > 10:
            ncol = max(1, n_tasks // 15)
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small', ncol=ncol)
        else:
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, f'{method_lowercase}_3d_{file_suffix}.png'), dpi=300)
        
        
        ax.get_legend().remove()
        plt.savefig(os.path.join(output_path, f'{method_lowercase}_3d_{file_suffix}_no_legend.png'), dpi=300)
        plt.close()
    
    
    df.to_csv(os.path.join(output_path, f'{method_lowercase}_data_{file_suffix}.csv'), index=False)
    
    
    if interactive:
        try:
            
            try:
                import plotly
                has_plotly = True
            except ImportError:
                has_plotly = False
                logger.warning("plotly, unable to generating visualization . using pip install plotly .")
            
            if has_plotly:
                
                interactive_file = create_interactive_visualization(
                    embedding_result, 
                    task_labels, 
                    output_path, 
                    ckpt_info, 
                    n_components,
                    method_name=method_name
                )
                logger.info(" creating visualization (): %s", interactive_file)
        except Exception as e:
            logger.warning(" creating visualization : %s", str(e))
    
    return df

def generate_distinct_colors(n):
    """Implementation helper."""
    if n <= 10:
        
        colors = ['#e6194B', '#3cb44b', '#ffe119', '#4363d8', '#f58231', 
                 '#911eb4', '#42d4f4', '#f032e6', '#bfef45', '#fabebe']
        return colors[:n]
    elif n <= 20:
        
        colors = ['#e6194B', '#3cb44b', '#ffe119', '#4363d8', '#f58231', 
                 '#911eb4', '#42d4f4', '#f032e6', '#bfef45', '#fabebe',
                 '#469990', '#e6beff', '#9A6324', '#fffac8', '#800000', 
                 '#aaffc3', '#808000', '#ffd8b1', '#000075', '#a9a9a9']
        return colors[:n]
    else:
        
        import colorsys
        colors = []
        for i in range(n):
            
            hue = i / n
            
            saturation = 0.8 + (i % 3) * 0.1  # 0.8-1.0
            value = 0.9 - (i % 3) * 0.1  # 0.7-0.9
            rgb = colorsys.hsv_to_rgb(hue, saturation, value)
            colors.append(rgb)
        return colors

def create_interactive_visualization(tsne_result, task_labels, output_path, ckpt_info, n_components=2, method_name='t-SNE'):
    """Implementation helper."""
    try:
        import plotly.graph_objects as go
        import plotly.io as pio
        import colorsys
    except ImportError:
        logger.warning("plotly support visualization : pip install plotly")
        return None
    
    
    os.makedirs(output_path, exist_ok=True)
    
    
    if isinstance(ckpt_info, list):
        if len(ckpt_info) == 1:
            ckpt_str = str(ckpt_info[0])
        else:
            ckpt_str = '_'.join([str(ck) for ck in ckpt_info])
    else:
        ckpt_str = str(ckpt_info)
    
    
    unique_tasks = np.unique(task_labels)
    n_tasks = len(unique_tasks)
    
    
    def generate_distinct_colors_rgb(n):
        """Implementation helper."""
        if n <= 10:
            
            hex_colors = ['#e6194B', '#3cb44b', '#ffe119', '#4363d8', '#f58231', 
                         '#911eb4', '#42d4f4', '#f032e6', '#bfef45', '#fabebe']
            rgb_colors = []
            for hex_color in hex_colors[:n]:
                
                hex_color = hex_color.lstrip('#')
                rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
                rgb_colors.append(f'rgb({rgb[0]}, {rgb[1]}, {rgb[2]})')
            return rgb_colors
        else:
            rgb_colors = []
            for i in range(n):
                hue = i / n
                saturation = 0.8 + (i % 3) * 0.1
                value = 0.9 - (i % 3) * 0.1
                rgb = colorsys.hsv_to_rgb(hue, saturation, value)
                rgb_color = f'rgb({int(rgb[0]*255)}, {int(rgb[1]*255)}, {int(rgb[2]*255)})'
                rgb_colors.append(rgb_color)
            return rgb_colors
    
    colors = generate_distinct_colors_rgb(n_tasks)
    
    
    point_size = 8 if n_tasks <= 15 else 6 if n_tasks <= 30 else 4
    point_opacity = 0.8 if n_tasks <= 15 else 0.7 if n_tasks <= 30 else 0.6
    
    
    fig = go.Figure()
    
    
    for i, task in enumerate(unique_tasks):
        mask = task_labels == task
        
        if n_components == 2:  # 2D
            fig.add_trace(go.Scatter(
                x=tsne_result[mask, 0],
                y=tsne_result[mask, 1],
                mode='markers',
                marker=dict(
                    color=colors[i],
                    size=point_size,
                    opacity=point_opacity,
                    line=dict(width=0.5, color='white')
                ),
                name=task,
                hovertemplate=f'<b> task :</b> {task}<br>' +
                              '<b>X:</b> %{x:.2f}<br>' +
                              '<b>Y:</b> %{y:.2f}<extra></extra>'
            ))
        else:  # 3D
            fig.add_trace(go.Scatter3d(
                x=tsne_result[mask, 0],
                y=tsne_result[mask, 1],
                z=tsne_result[mask, 2],
                mode='markers',
                marker=dict(
                    color=colors[i],
                    size=point_size,
                    opacity=point_opacity,
                    line=dict(width=0.2, color='white')
                ),
                name=task,
                hovertemplate=f'<b> task :</b> {task}<br>' +
                              '<b>X:</b> %{x:.2f}<br>' +
                              '<b>Y:</b> %{y:.2f}<br>' +
                              '<b>Z:</b> %{z:.2f}<extra></extra>'
            ))
    
    
    if isinstance(ckpt_info, list) and len(ckpt_info) > 1:
        title = f'{method_name} visualization ( checking )'
    else:
        title = f'{method_name} visualization ( checking {ckpt_str})'
    
    
    method_lowercase = method_name.lower().replace('-', '')
    
    
    legend_settings = {}
    if n_tasks <= 15:
        legend_settings = dict(
            yanchor="top",
            y=0.99,
            xanchor="right",
            x=1.15,
            font=dict(size=11)
        )
    elif n_tasks <= 30:
        legend_settings = dict(
            yanchor="top",
            y=0.99,
            xanchor="right",
            x=1.15,
            font=dict(size=9),
        )
    else:
        legend_settings = dict(
            orientation="v",
            yanchor="top",
            y=0.99,
            xanchor="right",
            x=1.15,
            font=dict(size=8),
            tracegroupgap=3
        )
    
    if n_components == 2:  # 2D
        fig.update_layout(
            title=dict(
                text=title,
                y=0.95,
                x=0.5,
                xanchor='center',
                yanchor='top',
                font=dict(
                    family="Arial", 
                    size=24
                )
            ),
            xaxis_title=f'{method_name} 1',
            yaxis_title=f'{method_name} 2',
            legend_title=' task ',
            template='plotly_white',
            width=1200,
            height=800,
            legend=legend_settings,
            margin=dict(l=50, r=150, b=50, t=100)
        )
    else:  # 3D
        fig.update_layout(
            title=dict(
                text=title,
                y=0.95,
                x=0.5,
                xanchor='center',
                yanchor='top',
                font=dict(
                    family="Arial", 
                    size=24
                )
            ),
            scene=dict(
                xaxis_title=f'{method_name} 1',
                yaxis_title=f'{method_name} 2',
                zaxis_title=f'{method_name} 3',
            ),
            legend_title=' task ',
            template='plotly_white',
            width=1200,
            height=900,
            legend=legend_settings,
            margin=dict(l=50, r=150, b=50, t=100)
        )
    
    
    output_file = os.path.join(output_path, f'interactive_{method_lowercase}_{ckpt_str}.html')
    fig.write_html(
        output_file, 
        include_plotlyjs='cdn',  
        config={
            'displaylogo': False,  
            'responsive': True,    
            'scrollZoom': True     
        }
    )
    
    logger.info(" visualization saving : %s", output_file)
    return output_file

def visualize_clustering(reduced_data, task_labels, cluster_labels, output_path, ckpt_info, 
                       n_components=2, method_name='KMEANS', interactive=None):
    """Implementation helper."""
    os.makedirs(output_path, exist_ok=True)
    
    
    unique_tasks = np.unique(task_labels)
    unique_clusters = np.unique(cluster_labels)
    n_tasks = len(unique_tasks)
    n_clusters = len(unique_clusters)
    
    
    
    if interactive is None:
        interactive = (n_tasks > 10 or n_clusters > 8)
    
    
    task_colors = sns.color_palette("husl", n_tasks)
    cluster_colors = sns.color_palette("tab10", n_clusters)
    
    
    if isinstance(ckpt_info, list):
        if len(ckpt_info) == 1:
            file_suffix = 'ckpt%s' % ckpt_info[0]
        else:
            file_suffix = 'multi_ckpt'
    else:
        file_suffix = 'ckpt%s' % ckpt_info
    
    
    df = pd.DataFrame()
    df['x'] = reduced_data[:, 0]
    df['y'] = reduced_data[:, 1]
    if n_components == 3:
        df['z'] = reduced_data[:, 2]
    df['task'] = task_labels
    df['cluster'] = cluster_labels
    
    
    df.to_csv(os.path.join(output_path, '%s_data_%s.csv' % (method_name.lower(), file_suffix)), index=False)
    
    
    if n_components == 2:
        
        plt.figure(figsize=(14, 12))
        sns.scatterplot(
            x='x', y='y', 
            hue='task', 
            data=df, 
            palette=sns.color_palette("husl", n_tasks),
            alpha=0.7, 
            s=30,
            edgecolor='w',
            linewidth=0.5
        )
        
        if method_name.upper() == 'DBSCAN':
            title_suffix = " (%s clusters, %s noise points)" % (n_clusters, list(cluster_labels).count(-1))
        else:
            title_suffix = " (%s clusters)" % n_clusters
            
        plt.title('%s Clustering Colored by Task%s' % (method_name, title_suffix))
        plt.xlabel('Component 1')
        plt.ylabel('Component 2')
        
        if n_tasks > 10:
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small')
        else:
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, '%s_by_task_%s.png' % (method_name.lower(), file_suffix)), dpi=300)
        plt.close()
        
        
        plt.figure(figsize=(14, 12))
        
        
        if method_name.upper() == 'DBSCAN':
            
            for cluster in sorted(unique_clusters):
                if cluster == -1:
                    continue  
                    
                mask = df['cluster'] == cluster
                plt.scatter(
                    df.loc[mask, 'x'], 
                    df.loc[mask, 'y'],
                    s=30,
                    color=cluster_colors[cluster % len(cluster_colors)],
                    alpha=0.7,
                    edgecolor='w',
                    linewidth=0.5,
                    label='Cluster %s' % cluster
                )
            
            
            noise_mask = df['cluster'] == -1
            if any(noise_mask):
                plt.scatter(
                    df.loc[noise_mask, 'x'], 
                    df.loc[noise_mask, 'y'],
                    s=30,
                    color='gray',
                    alpha=0.5,
                    marker='x',
                    label='Noise'
                )
        else:
            
            sns.scatterplot(
                x='x', y='y', 
                hue='cluster', 
                data=df, 
                palette=cluster_colors,
                alpha=0.7, 
                s=30,
                edgecolor='w',
                linewidth=0.5
            )
        
        plt.title('%s Clustering Result%s' % (method_name, title_suffix))
        plt.xlabel('Component 1')
        plt.ylabel('Component 2')
        
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, '%s_clusters_%s.png' % (method_name.lower(), file_suffix)), dpi=300)
        plt.close()
    
    else:  # 3D visualization
        from mpl_toolkits.mplot3d import Axes3D
        
        
        fig = plt.figure(figsize=(14, 12))
        ax = fig.add_subplot(111, projection='3d')
        
        for i, task in enumerate(unique_tasks):
            task_data = df[df['task'] == task]
            ax.scatter(
                task_data['x'], 
                task_data['y'], 
                task_data['z'], 
                label=task, 
                color=task_colors[i], 
                alpha=0.7, 
                s=30,
                edgecolors='w',
                linewidth=0.5
            )
        
        if method_name.upper() == 'DBSCAN':
            title_suffix = " (%s clusters, %s noise points)" % (n_clusters, list(cluster_labels).count(-1))
        else:
            title_suffix = " (%s clusters)" % n_clusters
            
        ax.set_title('%s 3D Clustering Colored by Task%s' % (method_name, title_suffix))
        ax.set_xlabel('Component 1')
        ax.set_ylabel('Component 2')
        ax.set_zlabel('Component 3')
        
        if n_tasks > 10:
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small')
        else:
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, '%s_3d_by_task_%s.png' % (method_name.lower(), file_suffix)), dpi=300)
        plt.close()
        
        
        fig = plt.figure(figsize=(14, 12))
        ax = fig.add_subplot(111, projection='3d')
        
        
        if method_name.upper() == 'DBSCAN':
            
            for cluster in sorted(unique_clusters):
                if cluster == -1:
                    continue  
                    
                mask = df['cluster'] == cluster
                ax.scatter(
                    df.loc[mask, 'x'], 
                    df.loc[mask, 'y'],
                    df.loc[mask, 'z'],
                    s=30,
                    color=cluster_colors[cluster % len(cluster_colors)],
                    alpha=0.7,
                    edgecolor='w',
                    linewidth=0.5,
                    label='Cluster %s' % cluster
                )
            
            
            noise_mask = df['cluster'] == -1
            if any(noise_mask):
                ax.scatter(
                    df.loc[noise_mask, 'x'], 
                    df.loc[noise_mask, 'y'],
                    df.loc[noise_mask, 'z'],
                    s=30,
                    color='gray',
                    alpha=0.5,
                    marker='x',
                    label='Noise'
                )
        else:
            
            for i, cluster in enumerate(sorted(unique_clusters)):
                mask = df['cluster'] == cluster
                ax.scatter(
                    df.loc[mask, 'x'], 
                    df.loc[mask, 'y'], 
                    df.loc[mask, 'z'],
                    label='Cluster %s' % cluster, 
                    color=cluster_colors[i % len(cluster_colors)], 
                    alpha=0.7, 
                    s=30,
                    edgecolors='w',
                    linewidth=0.5
                )
        
        ax.set_title('%s 3D Clustering Result%s' % (method_name, title_suffix))
        ax.set_xlabel('Component 1')
        ax.set_ylabel('Component 2')
        ax.set_zlabel('Component 3')
        
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, '%s_3d_clusters_%s.png' % (method_name.lower(), file_suffix)), dpi=300)
        plt.close()
    
    
    if interactive:
        try:
            
            try:
                import plotly
                has_plotly = True
            except ImportError:
                has_plotly = False
                logger.warning("plotly, unable to generating visualization . using pip install plotly .")
            
            if has_plotly:
                
                create_interactive_clustering_visualization(
                    reduced_data, 
                    task_labels, 
                    cluster_labels,
                    output_path, 
                    ckpt_info, 
                    n_components,
                    method_name=method_name
                )
                logger.info(" creating clustering visualization ()")
        except Exception as e:
            logger.warning(" creating visualization : %s", str(e))
    
    return df

def create_interactive_clustering_visualization(reduced_data, task_labels, cluster_labels, output_path, ckpt_info, n_components=2, method_name='KMEANS'):
    """Implementation helper."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        import plotly.io as pio
        import colorsys
    except ImportError:
        logger.warning("plotly support visualization : pip install plotly")
        return None
    
    
    os.makedirs(output_path, exist_ok=True)
    
    
    if isinstance(ckpt_info, list):
        if len(ckpt_info) == 1:
            ckpt_str = str(ckpt_info[0])
        else:
            ckpt_str = '_'.join([str(ck) for ck in ckpt_info])
    else:
        ckpt_str = str(ckpt_info)
    
    
    unique_tasks = np.unique(task_labels)
    unique_clusters = np.unique(cluster_labels)
    n_tasks = len(unique_tasks)
    n_clusters = len(unique_clusters)
    
    
    def generate_distinct_colors_rgb(n):
        """Implementation helper."""
        if n <= 10:
            
            hex_colors = ['#e6194B', '#3cb44b', '#ffe119', '#4363d8', '#f58231', 
                         '#911eb4', '#42d4f4', '#f032e6', '#bfef45', '#fabebe']
            rgb_colors = []
            for hex_color in hex_colors[:n]:
                
                hex_color = hex_color.lstrip('#')
                rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
                rgb_colors.append(f'rgb({rgb[0]}, {rgb[1]}, {rgb[2]})')
            return rgb_colors
        else:
            rgb_colors = []
            for i in range(n):
                hue = i / n
                saturation = 0.8 + (i % 3) * 0.1
                value = 0.9 - (i % 3) * 0.1
                rgb = colorsys.hsv_to_rgb(hue, saturation, value)
                rgb_color = f'rgb({int(rgb[0]*255)}, {int(rgb[1]*255)}, {int(rgb[2]*255)})'
                rgb_colors.append(rgb_color)
            return rgb_colors
    
    task_colors = generate_distinct_colors_rgb(n_tasks)
    cluster_colors = generate_distinct_colors_rgb(n_clusters)
    
    
    point_size = 8 if n_tasks <= 15 else 6 if n_tasks <= 30 else 4
    point_opacity = 0.8 if n_tasks <= 15 else 0.7 if n_tasks <= 30 else 0.6
    
    
    
    if n_components == 2:
        
        fig_task = go.Figure()
        fig_cluster = go.Figure()
        
        
        for i, task in enumerate(unique_tasks):
            mask = task_labels == task
            fig_task.add_trace(go.Scatter(
                x=reduced_data[mask, 0],
                y=reduced_data[mask, 1],
                mode='markers',
                marker=dict(
                    color=task_colors[i],
                    size=point_size,
                    opacity=point_opacity,
                    line=dict(width=0.5, color='white')
                ),
                name=task,
                hovertemplate=f'<b> task :</b> {task}<br>' +
                              '<b>X:</b> %{x:.2f}<br>' +
                              '<b>Y:</b> %{y:.2f}<br>' +
                              f'<b> clustering :</b> %{{customdata}}<extra></extra>',
                customdata=[f' clustering {c}' if c != -1 else 'Implementation detail.' for c in cluster_labels[mask]]
            ))
        
        
        for i, cluster in enumerate(unique_clusters):
            mask = cluster_labels == cluster
            
            if method_name.upper() == 'DBSCAN' and cluster == -1:
                
                fig_cluster.add_trace(go.Scatter(
                    x=reduced_data[mask, 0],
                    y=reduced_data[mask, 1],
                    mode='markers',
                    marker=dict(
                        color='gray',
                        symbol='x',
                        size=point_size,
                        opacity=point_opacity,
                        line=dict(width=0.5, color='white')
                    ),
                    name='Implementation detail.',
                    hovertemplate='<b> clustering :</b> <br>' +
                                  '<b>X:</b> %{x:.2f}<br>' +
                                  '<b>Y:</b> %{y:.2f}<br>' +
                                  '<b> task :</b> %{customdata}<extra></extra>',
                    customdata=task_labels[mask]
                ))
            else:
                
                cluster_name = f' clustering {cluster}' if cluster != -1 else 'Implementation detail.'
                fig_cluster.add_trace(go.Scatter(
                    x=reduced_data[mask, 0],
                    y=reduced_data[mask, 1],
                    mode='markers',
                    marker=dict(
                        color=cluster_colors[i] if cluster != -1 else 'gray',
                        size=point_size,
                        opacity=point_opacity,
                        line=dict(width=0.5, color='white')
                    ),
                    name=cluster_name,
                    hovertemplate=f'<b> clustering :</b> {cluster_name}<br>' +
                                  '<b>X:</b> %{x:.2f}<br>' +
                                  '<b>Y:</b> %{y:.2f}<br>' +
                                  '<b> task :</b> %{customdata}<extra></extra>',
                    customdata=task_labels[mask]
                ))
        
    else:  
        fig_task = go.Figure()
        fig_cluster = go.Figure()
        
        
        for i, task in enumerate(unique_tasks):
            mask = task_labels == task
            fig_task.add_trace(go.Scatter3d(
                x=reduced_data[mask, 0],
                y=reduced_data[mask, 1],
                z=reduced_data[mask, 2],
                mode='markers',
                marker=dict(
                    color=task_colors[i],
                    size=point_size,
                    opacity=point_opacity,
                    line=dict(width=0.2, color='white')
                ),
                name=task,
                hovertemplate=f'<b> task :</b> {task}<br>' +
                              '<b>X:</b> %{x:.2f}<br>' +
                              '<b>Y:</b> %{y:.2f}<br>' +
                              '<b>Z:</b> %{z:.2f}<br>' +
                              f'<b> clustering :</b> %{{customdata}}<extra></extra>',
                customdata=[f' clustering {c}' if c != -1 else 'Implementation detail.' for c in cluster_labels[mask]]
            ))
        
        
        for i, cluster in enumerate(unique_clusters):
            mask = cluster_labels == cluster
            
            if method_name.upper() == 'DBSCAN' and cluster == -1:
                
                fig_cluster.add_trace(go.Scatter3d(
                    x=reduced_data[mask, 0],
                    y=reduced_data[mask, 1],
                    z=reduced_data[mask, 2],
                    mode='markers',
                    marker=dict(
                        color='gray',
                        symbol='x',
                        size=point_size,
                        opacity=point_opacity,
                        line=dict(width=0.2, color='white')
                    ),
                    name='Implementation detail.',
                    hovertemplate='<b> clustering :</b> <br>' +
                                  '<b>X:</b> %{x:.2f}<br>' +
                                  '<b>Y:</b> %{y:.2f}<br>' +
                                  '<b>Z:</b> %{z:.2f}<br>' +
                                  '<b> task :</b> %{customdata}<extra></extra>',
                    customdata=task_labels[mask]
                ))
            else:
                
                cluster_name = f' clustering {cluster}' if cluster != -1 else 'Implementation detail.'
                fig_cluster.add_trace(go.Scatter3d(
                    x=reduced_data[mask, 0],
                    y=reduced_data[mask, 1],
                    z=reduced_data[mask, 2],
                    mode='markers',
                    marker=dict(
                        color=cluster_colors[i] if cluster != -1 else 'gray',
                        size=point_size,
                        opacity=point_opacity,
                        line=dict(width=0.2, color='white')
                    ),
                    name=cluster_name,
                    hovertemplate=f'<b> clustering :</b> {cluster_name}<br>' +
                                  '<b>X:</b> %{x:.2f}<br>' +
                                  '<b>Y:</b> %{y:.2f}<br>' +
                                  '<b>Z:</b> %{z:.2f}<br>' +
                                  '<b> task :</b> %{customdata}<extra></extra>',
                    customdata=task_labels[mask]
                ))
    
    
    if method_name.upper() == 'DBSCAN':
        noise_count = np.sum(cluster_labels == -1)
        cluster_count = n_clusters - (1 if -1 in unique_clusters else 0)
        title_suffix = f" ({cluster_count} clustering , {noise_count}status"
    else:
        title_suffix = f" ({n_clusters} clustering )"
    
    
    if isinstance(ckpt_info, list) and len(ckpt_info) > 1:
        ckpt_text = " checking "
    else:
        ckpt_text = f" checking {ckpt_str}"
    
    
    task_legend_settings = {}
    if n_tasks <= 15:
        task_legend_settings = dict(
            yanchor="top",
            y=0.99,
            xanchor="right",
            x=1.15,
            font=dict(size=11)
        )
    elif n_tasks <= 30:
        task_legend_settings = dict(
            yanchor="top",
            y=0.99,
            xanchor="right",
            x=1.15,
            font=dict(size=9),
        )
    else:
        task_legend_settings = dict(
            orientation="v",
            yanchor="top",
            y=0.99,
            xanchor="right",
            x=1.15,
            font=dict(size=8),
            tracegroupgap=3
        )
    
    cluster_legend_settings = {}
    if n_clusters <= 15:
        cluster_legend_settings = dict(
            yanchor="top",
            y=0.99,
            xanchor="right",
            x=1.15,
            font=dict(size=11)
        )
    elif n_clusters <= 30:
        cluster_legend_settings = dict(
            yanchor="top",
            y=0.99,
            xanchor="right",
            x=1.15,
            font=dict(size=9),
        )
    else:
        cluster_legend_settings = dict(
            orientation="v",
            yanchor="top",
            y=0.99,
            xanchor="right",
            x=1.15,
            font=dict(size=8),
            tracegroupgap=3
        )
    
    
    if n_components == 2:  # 2D
        fig_task.update_layout(
            title=dict(
                text=f'{method_name} clustering task {title_suffix} ({ckpt_text})',
                y=0.95,
                x=0.5,
                xanchor='center',
                yanchor='top',
                font=dict(
                    family="Arial", 
                    size=24
                )
            ),
            xaxis_title=' 1',
            yaxis_title=' 2',
            legend_title=' task ',
            template='plotly_white',
            width=1200,
            height=800,
            legend=task_legend_settings,
            margin=dict(l=50, r=150, b=50, t=100)
        )
        
        
        fig_cluster.update_layout(
            title=dict(
                text=f'{method_name} clustering result {title_suffix} ({ckpt_text})',
                y=0.95,
                x=0.5,
                xanchor='center',
                yanchor='top',
                font=dict(
                    family="Arial", 
                    size=24
                )
            ),
            xaxis_title=' 1',
            yaxis_title=' 2',
            legend_title=' clustering ',
            template='plotly_white',
            width=1200,
            height=800,
            legend=cluster_legend_settings,
            margin=dict(l=50, r=150, b=50, t=100)
        )
    else:  # 3D
        fig_task.update_layout(
            title=dict(
                text=f'{method_name} 3D clustering task {title_suffix} ({ckpt_text})',
                y=0.95,
                x=0.5,
                xanchor='center',
                yanchor='top',
                font=dict(
                    family="Arial", 
                    size=24
                )
            ),
            scene=dict(
                xaxis_title=' 1',
                yaxis_title=' 2',
                zaxis_title=' 3',
            ),
            legend_title=' task ',
            template='plotly_white',
            width=1200,
            height=900,
            legend=task_legend_settings,
            margin=dict(l=50, r=150, b=50, t=100)
        )
        
        
        fig_cluster.update_layout(
            title=dict(
                text=f'{method_name} 3D clustering result {title_suffix} ({ckpt_text})',
                y=0.95,
                x=0.5,
                xanchor='center',
                yanchor='top',
                font=dict(
                    family="Arial", 
                    size=24
                )
            ),
            scene=dict(
                xaxis_title=' 1',
                yaxis_title=' 2',
                zaxis_title=' 3',
            ),
            legend_title=' clustering ',
            template='plotly_white',
            width=1200,
            height=900,
            legend=cluster_legend_settings,
            margin=dict(l=50, r=150, b=50, t=100)
        )
    
    
    method_lowercase = method_name.lower()
    task_output_file = os.path.join(output_path, f'interactive_{method_lowercase}_by_task_{ckpt_str}.html')
    cluster_output_file = os.path.join(output_path, f'interactive_{method_lowercase}_clusters_{ckpt_str}.html')
    
    
    config = {
        'displaylogo': False,  
        'responsive': True,    
        'scrollZoom': True     
    }
    
    fig_task.write_html(
        task_output_file, 
        include_plotlyjs='cdn',  
        config=config
    )
    
    fig_cluster.write_html(
        cluster_output_file, 
        include_plotlyjs='cdn',
        config=config
    )
    
    logger.info(" clustering visualization saving :\n%s\n%s", task_output_file, cluster_output_file)
    return [task_output_file, cluster_output_file]