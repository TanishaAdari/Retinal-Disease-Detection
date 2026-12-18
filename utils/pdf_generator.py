"""
PDF Report Generator
Generates professional medical reports for retinal disease analysis
"""

import os
from datetime import datetime
from pathlib import Path
import logging

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.platypus import KeepTogether
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

from config.app_config import app_config
import json

logger = logging.getLogger(__name__)


class PDFReportGenerator:
    """Generates PDF reports for retinal disease analysis"""
    
    def __init__(self):
        self.page_width, self.page_height = A4
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()
        
        # Load disease information
        with open(app_config.DISEASE_INFO_PATH, 'r') as f:
            self.disease_info = json.load(f)
    
    def _setup_custom_styles(self):
        """Setup custom paragraph styles"""
        # Title style
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#2563EB'),
            spaceAfter=30,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold'
        ))
        
        # Section heading
        self.styles.add(ParagraphStyle(
            name='SectionHeading',
            parent=self.styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#1F2937'),
            spaceAfter=12,
            spaceBefore=20,
            fontName='Helvetica-Bold'
        ))
        
        # Subsection heading
        self.styles.add(ParagraphStyle(
            name='SubsectionHeading',
            parent=self.styles['Heading3'],
            fontSize=13,
            textColor=colors.HexColor('#374151'),
            spaceAfter=8,
            spaceBefore=12,
            fontName='Helvetica-Bold'
        ))
        
        # Body text
        self.styles.add(ParagraphStyle(
            name='AppBodyText',
            parent=self.styles['Normal'],
            fontSize=11,
            textColor=colors.HexColor('#1F2937'),
            spaceAfter=8,
            alignment=TA_JUSTIFY,
            leading=14
        ))
    
    def generate_report(self, patient_info, image_path, prediction_result, output_filename=None):
        """
        Generate PDF report
        
        Args:
            patient_info: dict with 'name' and 'age'
            image_path: path to the retinal image
            prediction_result: dict from disease_predictor
            output_filename: optional custom filename
            
        Returns:
            Path to generated PDF
        """
        try:
            # Generate filename if not provided
            if output_filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                patient_name_safe = patient_info['name'].replace(' ', '_')
                output_filename = f"report_{patient_name_safe}_{timestamp}.pdf"
            
            output_path = app_config.REPORTS_DIR / output_filename
            
            # Create PDF document
            doc = SimpleDocTemplate(
                str(output_path),
                pagesize=A4,
                rightMargin=0.75*inch,
                leftMargin=0.75*inch,
                topMargin=0.75*inch,
                bottomMargin=0.75*inch
            )
            
            # Build content
            story = []
            
            # Header
            story.extend(self._create_header())
            
            # Patient information
            story.extend(self._create_patient_info(patient_info))
            
            # Retinal image
            story.extend(self._create_image_section(image_path))
            
            # Analysis results
            story.extend(self._create_results_section(prediction_result))
            
            # Disease information
            predicted_class = prediction_result['predicted_class']
            story.extend(self._create_disease_info_section(predicted_class))
            
            # Footer disclaimer
            story.extend(self._create_disclaimer())
            
            # Build PDF
            doc.build(story)
            
            logger.info(f"PDF report generated: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error generating PDF report: {e}")
            raise
    
    def _create_header(self):
        """Create report header"""
        elements = []
        
        # Title
        title = Paragraph("Retinal Disease Analysis Report", self.styles['CustomTitle'])
        elements.append(title)
        
        # Date
        date_text = f"Report Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}"
        date_para = Paragraph(date_text, self.styles['AppBodyText'])
        elements.append(date_para)
        elements.append(Spacer(1, 0.3*inch))
        
        return elements
    
    def _create_patient_info(self, patient_info):
        """Create patient information section"""
        elements = []
        
        elements.append(Paragraph("Patient Information", self.styles['SectionHeading']))
        
        # Patient info table
        data = [
            ['Name:', patient_info['name']],
            ['Age:', f"{patient_info['age']} years"],
            ['Analysis Date:', datetime.now().strftime('%B %d, %Y')]
        ]
        
        table = Table(data, colWidths=[2*inch, 4*inch])
        table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 11),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.HexColor('#1F2937')),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ]))
        
        elements.append(table)
        elements.append(Spacer(1, 0.3*inch))
        
        return elements
    
    def _create_image_section(self, image_path):
        """Create retinal image section"""
        elements = []
        
        elements.append(Paragraph("Retinal Fundus Image", self.styles['SectionHeading']))
        
        # Add image (resize to fit)
        img = Image(str(image_path), width=4*inch, height=4*inch)
        elements.append(img)
        elements.append(Spacer(1, 0.3*inch))
        
        return elements
    
    def _create_results_section(self, prediction_result):
        """Create analysis results section"""
        elements = []
        
        elements.append(Paragraph("Analysis Results", self.styles['SectionHeading']))
        
        predicted_class = prediction_result['predicted_class']
        confidence = prediction_result['confidence']
        
        # Primary diagnosis
        diagnosis_text = f"<b>Diagnosis:</b> {predicted_class.replace('_', ' ')}"
        elements.append(Paragraph(diagnosis_text, self.styles['AppBodyText']))
        
        confidence_text = f"<b>Confidence:</b> {confidence:.1%}"
        elements.append(Paragraph(confidence_text, self.styles['AppBodyText']))
        elements.append(Spacer(1, 0.15*inch))
        
        # All predictions table
        elements.append(Paragraph("Detailed Predictions:", self.styles['SubsectionHeading']))
        
        all_preds = prediction_result['all_predictions']
        data = [['Disease', 'Confidence']]
        
        for disease, conf in sorted(all_preds.items(), key=lambda x: x[1], reverse=True):
            disease_name = disease.replace('_', ' ')
            data.append([disease_name, f"{conf:.1%}"])
        
        table = Table(data, colWidths=[3*inch, 2*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2563EB')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 11),
            ('ALIGN', (1, 1), (1, -1), 'CENTER'),
        ]))
        
        elements.append(table)
        elements.append(Spacer(1, 0.3*inch))
        
        return elements
    
    def _create_disease_info_section(self, predicted_class):
        """Create disease information section"""
        elements = []
        
        disease_data = self.disease_info.get(predicted_class, {})
        
        if not disease_data:
            return elements
        
        elements.append(Paragraph("Disease Information", self.styles['SectionHeading']))
        
        # Description
        if disease_data.get('description'):
            elements.append(Paragraph("<b>Description:</b>", self.styles['SubsectionHeading']))
            elements.append(Paragraph(disease_data['description'], self.styles['AppBodyText']))
        
        # Causes
        if disease_data.get('causes'):
            elements.append(Paragraph("<b>Common Causes:</b>", self.styles['SubsectionHeading']))
            for cause in disease_data['causes']:
                elements.append(Paragraph(f"• {cause}", self.styles['AppBodyText']))
        
        # Symptoms
        if disease_data.get('symptoms'):
            elements.append(Paragraph("<b>Symptoms:</b>", self.styles['SubsectionHeading']))
            for symptom in disease_data['symptoms']:
                elements.append(Paragraph(f"• {symptom}", self.styles['AppBodyText']))
        
        # Precautions
        if disease_data.get('precautions'):
            elements.append(Paragraph("<b>Precautions & Recommendations:</b>", self.styles['SubsectionHeading']))
            for precaution in disease_data['precautions']:
                elements.append(Paragraph(f"• {precaution}", self.styles['AppBodyText']))
        
        # Treatment (if not Normal)
        if disease_data.get('treatment') and predicted_class != 'Normal':
            elements.append(Paragraph("<b>Treatment Options:</b>", self.styles['SubsectionHeading']))
            for treatment in disease_data['treatment']:
                elements.append(Paragraph(f"• {treatment}", self.styles['AppBodyText']))
        
        elements.append(Spacer(1, 0.2*inch))
        
        return elements
    
    def _create_disclaimer(self):
        """Create disclaimer section"""
        elements = []
        
        disclaimer_text = """
        <b>IMPORTANT DISCLAIMER:</b> This report is generated by an AI-based retinal disease detection system 
        and is intended for screening purposes only. It should NOT be considered as a definitive medical diagnosis. 
        Please consult with a qualified ophthalmologist or healthcare professional for proper medical evaluation, 
        diagnosis, and treatment. The predictions provided are based on machine learning models and may not be 100% accurate.
        """
        
        disclaimer_style = ParagraphStyle(
            name='Disclaimer',
            parent=self.styles['AppBodyText'],
            fontSize=9,
            textColor=colors.HexColor('#6B7280'),
            alignment=TA_JUSTIFY,
            borderWidth=1,
            borderColor=colors.HexColor('#D1D5DB'),
            borderPadding=10,
            backColor=colors.HexColor('#F9FAFB')
        )
        
        elements.append(Spacer(1, 0.3*inch))
        elements.append(Paragraph(disclaimer_text, disclaimer_style))
        
        return elements


# Global generator instance
_generator = None

def get_generator():
    """Get or create the global PDF generator instance"""
    global _generator
    if _generator is None:
        _generator = PDFReportGenerator()
    return _generator
